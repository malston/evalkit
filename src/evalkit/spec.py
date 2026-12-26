"""Eval specs: declare an evaluation once, run it with one command.

An ``Eval`` bundles everything a run needs (dataset, task, scorers, runner
settings, pass thresholds) so that ``evalkit run evals/support.py`` means the
same thing on every laptop and, later, in CI.
"""
from __future__ import annotations

import importlib
import importlib.util
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

from .dataset import Dataset, DatasetError
from .loaders import load_dataset
from .runner import DEFAULT_MAX_ERROR_RATE, Runner, RunResult, Task
from .scorers import Scorer, score_names

__all__ = ["Eval", "SpecError", "load_evals"]

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# What can follow the name in a threshold key; the case verdict has no mean.
_SCORER_STATS = ("pass_rate", "mean", "pass@k", "pass^k")
_CASE_STATS = ("pass_rate", "pass@k", "pass^k")

# Frames from these folders say nothing about a mistake in the user's files.
_HIDDEN_FOLDERS = (Path(__file__).parent, Path(importlib.__file__).parent)


class SpecError(ValueError):
    """Raised when an eval spec can't be found or is invalid."""


class _CausedSpecError(SpecError):
    """A setup error that names where another error (its ``__cause__``) was raised, the kind and the text.

    The command line prints the traceback of the cause first.
    """

    def __init__(self, where: str, cause: BaseException, text: str | None = None) -> None:
        if text is None:
            try:
                text = str(cause)
            except (Exception, SystemExit):  # an error class can have a broken __str__
                text = ""
        text = " ".join(line.strip() for line in text.splitlines() if line.strip())
        super().__init__(f"{where}: {type(cause).__name__}" + (f": {text}" if text else ""))


@dataclass
class Eval:
    """A named, repeatable evaluation.

    ``dataset`` is a ``Dataset`` or a path (relative paths resolve against the
    file that defines the Eval); ``dataset_options`` go to ``load_dataset``.
    ``runner_options`` go to ``Runner`` (concurrency, retries, timeout_s, ...).
    ``subsets`` name tag selections to run with ``evalkit run --subset NAME``,
    e.g. ``{"first-look": {"tags": ["quick"]}, "fast": {"exclude_tags": ["slow"]}}``;
    each takes ``tags`` (any of them, or all with ``"match": "all"``) and
    ``exclude_tags``. A plain list is shorthand for ``{"tags": [...]}``.
    ``max_error_rate`` is the share of cases (of trials, when each case runs more
    than once) allowed to error (task or scorer
    exceptions, timeouts) before the run fails as untrustworthy; default 5%.
    ``thresholds`` map a score name to the minimum pass rate a run must reach,
    or ``"name:mean"`` to the minimum mean value (useful for continuous scores
    such as an LLM judge's dimensions). ``"case"`` sets a minimum for the share
    of cases that pass as a whole (see ``Runner``'s ``case_threshold``,
    ``required`` and ``weights``, which go in ``runner_options``). With trials these
    are shares of all trials; ``"name:pass@k"`` and ``"name:pass^k"``, also on
    ``"case"``, are the share of cases that pass at least one trial, or every trial.
    ``trials`` is how many times each case runs; ``evalkit run --trials N`` overrides it.
    ``run_facts`` say what shaped a run, such as the version of a prompt: a flat mapping of
    strings to strings, or a function that returns one. ``evalkit run`` calls it once, after
    ``runner()`` and before the first task, and saves the facts with the run. A comparison
    shows the ones that changed. They are saved and shown in full, so keep secrets out.
    ``match_facts`` name the ones that have to be equal in two runs for a comparison, such
    as the judge's model: name everything that grades the output.
    """

    name: str
    dataset: Dataset | str | Path
    task: Task
    scorers: Sequence[Scorer]
    dataset_options: Mapping[str, Any] = field(default_factory=dict)
    runner_options: Mapping[str, Any] = field(default_factory=dict)
    thresholds: Mapping[str, float] = field(default_factory=dict)
    subsets: Mapping[str, Any] = field(default_factory=dict)
    max_error_rate: float = DEFAULT_MAX_ERROR_RATE
    description: str = ""
    base_dir: Path | None = None
    trials: int = 1
    run_facts: Mapping[str, str] | Callable[[], Mapping[str, str]] = field(default_factory=dict)
    match_facts: Sequence[str] = ()

    def __post_init__(self) -> None:
        if not _NAME_RE.match(self.name):
            raise SpecError(f"Eval name {self.name!r} must be letters, digits, '.', '_' or '-'")
        self.check_threshold_keys(self.thresholds)
        for key, minimum in self.thresholds.items():
            if not (isinstance(minimum, (int, float)) and 0 <= minimum <= 1):
                raise SpecError(f"Eval {self.name!r}: threshold {key!r} must be in [0, 1], got {minimum!r}")
        if not 0 <= self.max_error_rate <= 1:
            raise SpecError(f"Eval {self.name!r}: max_error_rate must be in [0, 1]")
        if self.trials < 1:
            raise SpecError(f"Eval {self.name!r}: trials must be >= 1, got {self.trials}")
        if "trials" in self.runner_options:
            # Two settings for one number could disagree.
            raise SpecError(f"Eval {self.name!r}: trials can't go in runner_options; use Eval(trials=...)")
        subsets = {}
        for key, sub in self.subsets.items():
            if isinstance(sub, (list, tuple)):
                sub = {"tags": list(sub)}
            if not isinstance(sub, Mapping) or set(sub) - {"tags", "exclude_tags", "match"}:
                raise SpecError(f"Eval {self.name!r}: subset {key!r} must be a list of tags or a dict "
                                "with tags, exclude_tags and match")
            for tag_key in ("tags", "exclude_tags"):
                # A bare string would be read as a list of its characters.
                value = sub.get(tag_key)
                if isinstance(value, str):
                    raise SpecError(f"Eval {self.name!r}: subset {key!r} {tag_key} must be a list of tags, "
                                    f'not a string; write {{"{tag_key}": ["{value}"]}}')
            if sub.get("match", "any") not in ("any", "all"):
                raise SpecError(f"Eval {self.name!r}: subset {key!r} match must be 'any' or 'all'")
            subsets[key] = dict(sub)
        self.subsets = subsets
        if self.base_dir is None:
            # Resolve relative dataset paths against the defining file, not the cwd.
            caller = sys._getframe(2).f_globals.get("__file__")
            self.base_dir = Path(caller).resolve().parent if caller else Path.cwd()

    def load_dataset(self) -> Dataset:
        if isinstance(self.dataset, Dataset):
            return self.dataset
        path = Path(self.dataset)
        if not path.is_absolute():
            path = (self.base_dir or Path.cwd()) / path
        return load_dataset(path, **dict(self.dataset_options))

    def runner(self, **overrides: Any) -> Runner:
        options = {"name": self.name, "trials": self.trials, **self.runner_options,
                   **{k: v for k, v in overrides.items() if v is not None}}
        return Runner(self.task, list(self.scorers), **options)

    def check_threshold_keys(self, thresholds: Mapping[str, float]) -> None:
        """Raise SpecError when a threshold names an unknown scorer or statistic."""
        names = {n for s in self.scorers for n in score_names(s)}
        unknown = {k.partition(":")[0] for k in thresholds} - names - {"case"}
        if unknown:
            raise SpecError(f"Eval {self.name!r}: thresholds for unknown scorers {sorted(unknown)} "
                            f"(have {sorted(names)})")
        for key in thresholds:
            name, _, stat = key.partition(":")
            allowed = _CASE_STATS if name == "case" else _SCORER_STATS
            if stat and stat not in allowed:
                use = ", ".join(f":{s}" for s in allowed[:-1]) + f" or :{allowed[-1]}"
                raise SpecError(f"Eval {self.name!r}: unknown statistic {stat!r} in the threshold "
                                f"{key!r}; use {use}")

    def check_thresholds(self, result: RunResult,
                         extra: Mapping[str, float] | None = None) -> list[str]:
        """Return a message per threshold that the result is below."""
        self.check_threshold_keys(extra or {})
        thresholds = {**self.thresholds, **(extra or {})}
        summary = result.summary()
        problems = []
        for key, minimum in sorted(thresholds.items()):
            scorer_name, _, stat = key.partition(":")
            if scorer_name != "case" and scorer_name not in summary:
                problems.append(f"{scorer_name}: no such scorer (have {sorted(summary)})")
            elif stat in ("pass@k", "pass^k"):
                rates = result.trial_rates(None if scorer_name == "case" else scorer_name)
                value = rates.pass_at_k if stat == "pass@k" else rates.pass_hat_k
                if value < minimum:
                    problems.append(f"{scorer_name}: {stat} {value:.1%} is below the threshold {minimum:.1%}")
            elif scorer_name == "case":
                if result.case_pass_rate < minimum:
                    problems.append(f"{result.unit}s: pass rate {result.case_pass_rate:.1%} "
                                    f"is below the threshold {minimum:.1%}")
            elif stat == "mean" and summary[scorer_name].mean < minimum:
                problems.append(f"{scorer_name}: mean {summary[scorer_name].mean:.1%} "
                                f"is below the threshold {minimum:.1%}")
            elif stat != "mean" and summary[scorer_name].pass_rate < minimum:
                problems.append(f"{scorer_name}: pass rate {summary[scorer_name].pass_rate:.1%} "
                                f"is below the threshold {minimum:.1%}")
        return problems


def _read_facts(ev: Eval) -> dict[str, Any]:
    """What ``run.json`` saves about the eval's run facts, checked; nothing for an eval without them.

    Not a method: a subclass of ``Eval`` may have one of any name.
    """
    facts = ev.run_facts
    if callable(facts):
        try:
            facts = facts()
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # the function can call sys.exit()
            raise _CausedSpecError(f"Eval {ev.name!r}", e) from e
    expected = f"Eval {ev.name!r}: run_facts must be a mapping of strings to strings"
    if not isinstance(facts, Mapping):
        raise SpecError(f"{expected}, got {type(facts).__name__}")
    for key, value in facts.items():
        if not isinstance(key, str):
            raise SpecError(f"{expected}, but the key {key!r} is {type(key).__name__}")
        if not isinstance(value, str):
            raise SpecError(f"{expected}, but the value of {key!r} is {type(value).__name__}")
    if isinstance(ev.match_facts, str):  # it would be read as a list of its characters
        raise SpecError(f"Eval {ev.name!r}: match_facts must be a list of names, not a string; "
                        f"write [{ev.match_facts!r}]")
    names = list(dict.fromkeys(ev.match_facts))
    for name in names:
        if name not in facts:
            raise SpecError(f"Eval {ev.name!r}: match_facts names {name!r}, which this run's facts lack "
                            f"(they have: {', '.join(facts) or 'none'})")
    return {**({"run_facts": dict(facts)} if facts else {}), **({"match_facts": names} if names else {})}


def load_evals(ref: str) -> list[Eval]:
    """Find evals from ``path/to/file.py``, ``file.py:attr``, ``package.module`` or ``module:attr``.

    Without ``:attr``, every ``Eval`` defined at module level is returned, in
    definition order. ``attr`` may name an Eval or a list/dict of Evals.

    An error that the file raises while it loads becomes a ``SpecError`` with that error as its ``__cause__``.
    """
    target, _, attr = ref.partition(":")
    try:
        module = _import(target)
    except (KeyboardInterrupt, SpecError, DatasetError):
        raise
    except BaseException as e:  # sys.exit(0) in the file would end evalkit as if every check passed
        raise _load_error(target, e) from e
    if attr:
        if not hasattr(module, attr):
            raise SpecError(f"{target} has no attribute {attr!r}")
        found = _evals_in(getattr(module, attr))
        if not found:
            raise SpecError(f"{ref} is not an Eval or a collection of Evals")
        return found
    found = [v for v in vars(module).values() if isinstance(v, Eval)]
    if not found:
        raise SpecError(f"No Eval objects defined in {target}")
    return found


def _evals_in(obj: Any) -> list[Eval]:
    if isinstance(obj, Eval):
        return [obj]
    if isinstance(obj, Mapping):
        obj = list(obj.values())
    if isinstance(obj, (list, tuple)) and all(isinstance(o, Eval) for o in obj):
        return list(obj)
    return []


def _import(target: str) -> Any:
    path = Path(target)
    if target.endswith(".py") or path.exists():
        if not path.is_file():
            raise SpecError(f"Eval file not found: {target}")
        path = path.resolve()
        module_name = f"_evalkit_spec_{abs(hash(str(path)))}"
        if module_name in sys.modules:
            return sys.modules[module_name]
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise SpecError(f"Can't import {target}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        # Let the spec import helpers that sit next to it.
        folder = str(path.parent)
        sys.path.insert(0, folder)
        loaded = False
        try:
            spec.loader.exec_module(module)
            loaded = True
        finally:
            if not loaded:
                sys.modules.pop(module_name, None)
            if folder in sys.path:  # the file can change sys.path itself
                sys.path.remove(folder)
        return module
    try:
        return importlib.import_module(target)
    except ModuleNotFoundError as e:
        if _user_frames(e):  # the module exists, and an import inside it failed
            raise
        raise SpecError(f"Can't import {target!r}: {e}") from None


def _user_frames(error: BaseException) -> list[TracebackType]:
    """The entries of the error's traceback that are not in evalkit's or importlib's own code, outermost first."""
    frames, tb = [], error.__traceback__
    while tb is not None:
        # The module's file, not the code's: the __init__ that a dataclass generates has no file of its own.
        if Path(tb.tb_frame.f_globals.get("__file__") or "").parent not in _HIDDEN_FOLDERS:
            frames.append(tb)
        tb = tb.tb_next
    return frames


def _load_error(target: str, error: BaseException) -> SpecError:
    """The setup error for an ``error`` that the eval file ``target`` raised while it loaded."""
    frames = _user_frames(error)
    if frames:
        # A package can raise before its module, the eval file, loads.
        in_file = [tb for tb in frames if tb.tb_frame.f_globals.get("__name__") == target] or frames
        file = in_file[0].tb_frame.f_code.co_filename
        line = [tb.tb_lineno for tb in in_file if tb.tb_frame.f_code.co_filename == file][-1]
        return _CausedSpecError(f"{file}:{line}", error)
    if isinstance(error, SyntaxError) and error.filename:  # in the eval file itself, so none of its code ran
        return _CausedSpecError(f"{error.filename}:{error.lineno}", error, error.msg)
    return _CausedSpecError(target, error)
