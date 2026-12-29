"""Runner: apply a task to every example, then every scorer to every output.

With ``trials=N`` it does that N times per example, and each trial is a result of its own.

A run can be long and cost money, so the runner is built to finish it:

* Bounded concurrency. Sync tasks run in worker threads and async tasks on the
  event loop, never more than ``concurrency`` at once.
* Failure isolation. A task that raises or times out, or a scorer that crashes,
  is recorded on that example and the run carries on. One bad case never
  loses the rest.
* Retries with exponential backoff for transient task errors (rate limits).
* Results come back in dataset order, then trial order, with latency per trial, and can be
  streamed to a callback as they finish for progress bars or incremental saves.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import statistics
import time
import traceback
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import Dataset, Example, refused_by_json, writable, writable_dict
from .scorers import Score, Scorer, score_names
from .trials import pass_at_k, pass_hat_k

__all__ = ["Runner", "ExampleResult", "RunResult", "ScorerSummary", "TrialRates", "TaskError",
           "FatalTaskError", "ErrorGroup", "DEFAULT_MAX_ERROR_RATE", "DEFAULT_CASE_THRESHOLD"]

# A case passes when the weighted average of its scores reaches this (Runner(case_threshold=...)).
DEFAULT_CASE_THRESHOLD = 0.5

# Above this share of trials with errors, the scores say more about the errors than about the
# system under test.
DEFAULT_MAX_ERROR_RATE = 0.05

# The terminal summary names this many cases that failed a trial.
_MAX_FAILED_CASES = 10

Task = Callable[[Any], Any] | Callable[[Any], Awaitable[Any]]


class TaskError(RuntimeError):
    """Raised by ``RunResult.raise_on_errors`` when any task failed."""


class _RunnerTimeout(Exception):
    """The runner's own per-task timeout fired (as opposed to the task raising TimeoutError)."""


class FatalTaskError(Exception):
    """Raise from a task for errors that retrying can't fix (a missing API key, a bad config).

    The runner records it on the example without retrying.
    """


@dataclass(frozen=True)
class ExampleResult:
    """Everything that happened in one trial of one example: output, scores, timing, errors."""

    example: Example
    output: Any
    scores: dict[str, Score]
    latency_s: float
    attempts: int = 1
    error: str | None = None
    case_score: float | None = None
    case_passed: bool | None = None
    trial: int = 1  # 1 to the run's number of trials
    # Where text was saved for a value that JSON refuses: output, input, expected, metadata or scores.NAME.
    saved_as_text: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        """The case verdict: its weighted average score met the case threshold and every
        required scorer passed (see ``Runner``). Results built without a verdict fall back
        to "the task succeeded and every scorer passed"."""
        if self.case_passed is not None:
            return self.case_passed
        return self.error is None and all(s.passed for s in self.scores.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.example.id,
            "trial": self.trial,
            "input": self.example.input,
            "expected": self.example.expected,
            "metadata": dict(self.example.metadata),
            "tags": sorted(self.example.tags),
            "output": self.output,
            "error": self.error,
            "latency_s": round(self.latency_s, 6),
            "attempts": self.attempts,
            "case_score": None if self.case_score is None else round(self.case_score, 6),
            "case_passed": self.case_passed,
            "scores": {name: s.to_dict() for name, s in self.scores.items()},
            **({"saved_as_text": list(self.saved_as_text)} if self.saved_as_text else {}),
        }


@dataclass(frozen=True)
class ErrorGroup:
    """Errors that look alike (same source, same message shape), most common first in a report."""

    source: str              # "task", or the name(s) of the scorer(s) that errored
    message: str             # a representative message
    count: int               # trials affected
    example_ids: tuple[str, ...]  # the first five cases affected
    more_ids: bool = False   # more than five cases were affected


@dataclass(frozen=True)
class ScorerSummary:
    name: str
    n: int
    mean: float
    pass_rate: float
    n_passed: int
    n_scorer_errors: int


@dataclass(frozen=True)
class TrialRates:
    """How repeatable a run's cases are, with k = the trials per case: the share of cases
    that passed at least one trial (pass@k) and the share that passed every trial (pass^k)."""

    pass_at_k: float
    pass_hat_k: float


@dataclass
class RunResult:
    """The outcome of one ``Runner.run``: one result per trial of each example, plus run metadata.

    ``len(result)`` and every rate over ``results`` count trials, which are the cases when each
    ran once.

    A run that was interrupted, or that still goes on, is ``incomplete``: ``results`` has only the trials that
    finished, ``planned_trials`` says how many there were to be, and ``duration_s`` is None.
    """

    results: list[ExampleResult]
    scorer_names: list[str]
    dataset_name: str
    dataset_fingerprint: str
    run_id: str
    started_at: str
    duration_s: float | None
    config: dict[str, Any] = field(default_factory=dict)
    planned_trials: int | None = None  # None for a whole run

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    @property
    def incomplete(self) -> bool:
        return self.planned_trials is not None

    # ---- trials ------------------------------------------------------

    # Counted from the results: by() and by_tag() build runs with no config, and a run saved
    # before trials has no trial count in its config. An incomplete run always has one.

    def passes_by_case(self, scorer: str | None = None) -> dict[str, tuple[int, int]]:
        """(trials passed, trials run) per example id, in dataset order: for the case verdict,
        or with ``scorer`` for that scorer."""
        if scorer is not None and scorer not in self.scorer_names:
            raise KeyError(f"Unknown scorer {scorer!r}; have {self.scorer_names}")
        out: dict[str, tuple[int, int]] = {}
        for r in self.results:
            passes, trials = out.get(r.example.id, (0, 0))
            passed = r.passed if scorer is None else r.scores[scorer].passed
            out[r.example.id] = (passes + bool(passed), trials + 1)
        return out

    def fewest_passes_first(self) -> list[tuple[str, tuple[int, int]]]:
        """``passes_by_case()`` for the case verdict, worst cases first, then dataset order."""
        return sorted(self.passes_by_case().items(), key=lambda item: item[1][0])

    def trial_rates(self, scorer: str | None = None) -> TrialRates:
        """pass@k and pass^k averaged over cases: for the case verdict, or with ``scorer`` for
        that scorer."""
        counts = self.passes_by_case(scorer).values()
        if not counts:
            return TrialRates(0.0, 0.0)
        return TrialRates(statistics.fmean(pass_at_k(c, n, k=n) for c, n in counts),
                          statistics.fmean(pass_hat_k(c, n, k=n) for c, n in counts))

    @property
    def n_cases(self) -> int:
        return len({r.example.id for r in self.results})

    @property
    def trials(self) -> int:
        """How many times each case ran, or was to run in an incomplete run."""
        if self.incomplete:
            return self.config["trials"]
        return max(Counter(r.example.id for r in self.results).values(), default=1)

    @property
    def unit(self) -> str:
        """What one result is called in messages: a "case", or a "trial" when cases ran more than once."""
        return "case" if self.trials == 1 else "trial"

    # ---- aggregates --------------------------------------------------

    @property
    def errors(self) -> list[ExampleResult]:
        """Trials where the task itself failed (exception or timeout)."""
        return [r for r in self.results if r.error is not None]

    @property
    def every_task_failed(self) -> bool:
        """The run has trials and every task failed, so there are no scores at all. Scorer
        errors do not count: a trial whose task ran has an output, and may have real scores."""
        return bool(self.results) and len(self.errors) == len(self.results)

    @property
    def case_pass_rate(self) -> float:
        """Share of trials whose verdict passed (weighted average >= threshold, required scorers passed)."""
        return sum(r.passed for r in self.results) / len(self.results) if self.results else 0.0

    def case_rule(self) -> str:
        """The case pass rule this run used, in words."""
        t = self.config.get("case_threshold")
        if t is None:
            return "every scorer passes"
        rule = f"average score ≥ {t:.0%}"
        # Only scores in the average count: a weight of 0 (a judge's derived overall score)
        # leaves its score out rather than weighting it.
        weights = self.config.get("weights") or {}
        if len({w for w in weights.values() if w > 0}) > 1:
            rule = rule.replace("average", "weighted average")
        required = self.config.get("required") or []
        if required:
            rule += " and " + ", ".join(required) + " must pass"
        return rule

    @property
    def errored_cases(self) -> list[ExampleResult]:
        """Trials with any error: the task failed, a scorer crashed on its output, or a
        judge sample failed."""
        return [r for r in self.results
                if r.error is not None or any(s.error for s in r.scores.values())]

    @property
    def error_rate(self) -> float:
        """Share of trials with any error. Above a few percent, distrust the aggregate scores."""
        return len(self.errored_cases) / len(self.results) if self.results else 0.0

    def error_groups(self) -> list[ErrorGroup]:
        """Errors grouped by where they happened and what they say, most common first.

        One trial counts once per group. Scorers that fail together with the same
        message (an LLM judge's dimensions) form one group, and scores zeroed
        because the task failed are counted under the task, not the scorers.
        """
        groups: dict[tuple[str, str], list[str]] = {}
        messages: dict[tuple[str, str], str] = {}
        for r in self.results:
            if r.error is not None:
                found = {("task", _error_shape(r.error)): r.error}
            else:
                by_msg: dict[str, list[str]] = {}
                for name, s in r.scores.items():
                    if s.error:
                        by_msg.setdefault(s.error, []).append(name)
                found = {(", ".join(names), _error_shape(msg)): msg for msg, names in by_msg.items()}
            for key, msg in found.items():
                groups.setdefault(key, []).append(r.example.id)
                messages.setdefault(key, msg)
        out = []
        for (src, shape), ids in groups.items():
            distinct = tuple(dict.fromkeys(ids))
            out.append(ErrorGroup(src, messages[(src, shape)], len(ids), distinct[:5], len(distinct) > 5))
        return sorted(out, key=lambda g: (-g.count, g.source, g.message))

    def health(self, max_error_rate: float = DEFAULT_MAX_ERROR_RATE) -> list[str]:
        """Problems that make this run's scores untrustworthy; empty when it is healthy.

        A run in which every task failed has no scores at all, so it is a problem at any
        ``max_error_rate``, including 1.
        """
        if not self.results:
            return []
        if not self.every_task_failed and self.error_rate <= max_error_rate:
            return []
        top = self.error_groups()[0]
        counts = f"{len(self.errored_cases)} of {len(self)} {self.unit}s ({self.error_rate:.1%}) had errors"
        if self.every_task_failed:
            problem = f"Every task failed: {counts}, so there are no scores to read."
        else:
            problem = (f"{counts}, above the {max_error_rate:.0%} limit, so the scores are not "
                       "trustworthy.")
        return [f"{problem} Most common ({top.count} {self.unit}s, {top.source}): {top.message}"]

    def summary(self) -> dict[str, ScorerSummary]:
        """Mean value and pass rate per scorer, over all trials of all examples.

        Task failures count as zeros: a model that crashes on 10% of inputs
        should not look better than one that answers them wrongly.
        """
        out = {}
        n = len(self.results)
        for name in self.scorer_names:
            scores = [r.scores[name] for r in self.results]
            n_passed = sum(bool(s.passed) for s in scores)
            out[name] = ScorerSummary(
                name=name, n=n,
                mean=statistics.fmean(s.value for s in scores) if n else 0.0,
                pass_rate=n_passed / n if n else 0.0,
                n_passed=n_passed,
                n_scorer_errors=sum(1 for r in self.results
                                    if r.error is None and r.scores[name].error),
            )
        return out

    def failures(self, scorer: str | None = None) -> list[ExampleResult]:
        """Trials whose case verdict failed: the average score was below ``case_threshold``,
        a required scorer failed, or the task errored. With ``scorer``, the trials that
        failed that scorer, whatever their verdict."""
        if scorer is None:
            return [r for r in self.results if not r.passed]
        if scorer not in self.scorer_names:
            raise KeyError(f"Unknown scorer {scorer!r}; have {self.scorer_names}")
        return [r for r in self.results if not r.scores[scorer].passed]

    def by(self, metadata_key: str) -> dict[Any, dict[str, ScorerSummary]]:
        """Summaries broken down by a metadata field, e.g. ``result.by("category")``."""
        groups: dict[Any, list[ExampleResult]] = {}
        for r in self.results:
            groups.setdefault(r.example.metadata.get(metadata_key), []).append(r)
        return {k: RunResult(v, self.scorer_names, self.dataset_name, self.dataset_fingerprint,
                             self.run_id, self.started_at, 0.0).summary()
                for k, v in groups.items()}

    def by_tag(self) -> dict[str, dict[str, ScorerSummary]]:
        """Summaries for the examples carrying each tag (each trial counts once per tag)."""
        groups: dict[str, list[ExampleResult]] = {}
        for r in self.results:
            for tag in r.example.tags:
                groups.setdefault(tag, []).append(r)
        return {k: RunResult(groups[k], self.scorer_names, self.dataset_name, self.dataset_fingerprint,
                             self.run_id, self.started_at, 0.0).summary()
                for k in sorted(groups)}

    def latency(self) -> dict[str, float]:
        lat = sorted(r.latency_s for r in self.results)
        if not lat:
            return {}
        def pct(p: float) -> float:
            return lat[min(len(lat) - 1, int(p * len(lat)))]
        return {"mean": statistics.fmean(lat), "p50": pct(0.50), "p95": pct(0.95), "max": lat[-1]}

    def raise_on_errors(self) -> RunResult:
        if self.errors:
            first = self.errors[0]
            raise TaskError(f"{len(self.errors)} of {len(self)} tasks failed; "
                            f"first ({first.example.id!r}): {first.error}")
        return self

    # ---- output ------------------------------------------------------

    def format_summary(self) -> str:
        """A plain-text table of the summary, for terminals and logs."""
        rows = self.summary()
        repeated = self.trials > 1 and not self.incomplete  # pass@k and pass^k need every trial
        verdict = "case verdict"
        width = max([len("scorer"), *(len(n) for n in rows), *([len(verdict)] if repeated else [])])

        def rates(scorer: str | None) -> str:
            if not repeated:
                return ""
            r = self.trial_rates(scorer)
            return f"{r.pass_at_k:>6.1%} | {r.pass_hat_k:>6.1%} | "

        size = f"{self.n_cases} cases, {self.trials} trials each" if repeated else f"{len(self)} examples"
        size = (f"incomplete: {len(self)} of {self.planned_trials} trials finished" if self.incomplete
                else f"{size}, {self.duration_s:.1f}s")
        n_err = f"{len(self.errored_cases)}{' trials' if self.trials > 1 else ''}"
        k_columns = f"{'pass@k':>6} | {'pass^k':>6} | " if repeated else ""
        lines = [
            f"Run {self.run_id} on {self.dataset_name!r} ({size}, "
            f"{n_err} with errors ({self.error_rate:.1%}), "
            f"{len(self.errors)} task errors)",
            f"{'scorer':<{width}} | {'mean':>6} | {'pass':>6} | {k_columns}{'passed':>9} | errors",
            "-" * (width + 38 + len(k_columns)),
        ]
        for s in rows.values():
            lines.append(f"{s.name:<{width}} | {s.mean:>6.1%} | {s.pass_rate:>6.1%} | {rates(s.name)}"
                         f"{s.n_passed:>4}/{s.n:<4} | {s.n_scorer_errors}")
        n_pass = sum(r.passed for r in self.results)
        if repeated:
            lines.append(f"{verdict:<{width}} | {'':>6} | {self.case_pass_rate:>6.1%} | {rates(None)}"
                         f"{n_pass:>4}/{len(self):<4} |")
        lines.append(f"{self.unit}s passed: {n_pass}/{len(self)} ({self.case_pass_rate:.1%}); "
                     f"rule: {self.case_rule()}")
        failed = [f"{id} {n - passes}/{n}" for id, (passes, n) in self.fewest_passes_first() if passes < n]
        if repeated and failed:
            more = len(failed) - _MAX_FAILED_CASES
            lines.append("trials failed: " + ", ".join(failed[:_MAX_FAILED_CASES])
                         + (f" and {more} more" if more > 0 else ""))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        if self.incomplete:  # no duration and no totals, so an older evalkit does not take it for a whole run
            return {
                "run_id": self.run_id,
                "started_at": self.started_at,
                "dataset": {"name": self.dataset_name, "fingerprint": self.dataset_fingerprint},
                "config": self.config,
                "incomplete": True,
                "planned_trials": self.planned_trials,
            }
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "duration_s": round(self.duration_s, 3),
            "dataset": {"name": self.dataset_name, "fingerprint": self.dataset_fingerprint},
            "config": self.config,
            "summary": {k: vars(v) for k, v in self.summary().items()},
            "latency": self.latency(),
            "case_pass_rate": round(self.case_pass_rate, 6),
            "n_task_errors": len(self.errors),
            "n_errored_cases": len(self.errored_cases),
            "error_rate": round(self.error_rate, 6),
        }

    def save(self, directory: str | Path) -> Path:
        """Write ``results.jsonl`` and then ``run.json`` (metadata + summary) under ``directory/run_id``.

        Each file takes the place of an earlier one in one step. A value that JSON refuses is saved as text.
        """
        out = Path(directory) / self.run_id
        out.mkdir(parents=True, exist_ok=True)
        replace_file(out / "results.jsonl", (result_line(r) for r in self.results))
        replace_file(out / "run.json", [json.dumps(self.to_dict(), indent=2, default=str)])
        return out

    @classmethod
    def load(cls, directory: str | Path, *, allow_incomplete: bool = False) -> RunResult:
        """Read a run written by ``save`` or ``evalkit run`` back in, for comparison and reporting.

        A ``ValueError`` says when results or scores are missing, or when there are too many results. It also
        refuses a run that has not finished: ``allow_incomplete=True`` gives the trials of it that did.
        """
        d = Path(directory)
        incomplete = False
        try:
            meta = json.loads((d / "run.json").read_text())
            incomplete = isinstance(meta, dict) and bool(meta.get("incomplete"))
            if incomplete and not allow_incomplete:
                raise ValueError(f"{d} is an incomplete run; RunResult.load(folder, allow_incomplete=True) gives its "
                                 "finished trials")
            text = (d / "results.jsonl").read_text(encoding="utf-8")
        except FileNotFoundError as e:
            if not incomplete:
                raise FileNotFoundError(f"{d} is not a saved evalkit run (missing {Path(e.filename).name})") from None
            text = ""  # stopped before the first trial
        scorer_names = list(meta["config"].get("scorers") or meta["summary"].keys())
        results = []
        lines = text.splitlines()
        for i, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if incomplete and i == len(lines) and not text.endswith("\n"):
                    break  # stopped in the middle of this line
                raise
            ex = Example(id=row["id"], input=row["input"], expected=row.get("expected"),
                         metadata=row.get("metadata") or {}, tags=row.get("tags") or ())
            scores = {name: Score(name=name, value=s["value"], passed=s["passed"],
                                  reason=s.get("reason", ""), metadata=s.get("metadata", {}),
                                  error=s.get("error"))
                      for name, s in row["scores"].items()}
            results.append(ExampleResult(ex, row.get("output"), scores, row.get("latency_s", 0.0),
                                         row.get("attempts", 1), row.get("error"),
                                         row.get("case_score"), row.get("case_passed"),
                                         row.get("trial", 1), tuple(row.get("saved_as_text", ()))))
        run = cls(results=results, scorer_names=scorer_names,
                  dataset_name=meta["dataset"]["name"], dataset_fingerprint=meta["dataset"]["fingerprint"],
                  run_id=meta["run_id"], started_at=meta["started_at"],
                  duration_s=None if incomplete else meta["duration_s"], config=meta.get("config", {}),
                  planned_trials=meta["planned_trials"] if incomplete else None)
        if incomplete and len(run) > run.planned_trials:
            raise ValueError(f"results.jsonl has {len(run)} result(s), but run.json plans {run.planned_trials}")
        # Every line can be whole and the file not: save() can be killed between two lines.
        for saved in (meta.get("summary") or {}).values():
            if saved.get("n", len(run)) != len(run):
                raise ValueError(f"results.jsonl has {len(run)} result(s), but run.json counts {saved['n']}")
        for r in results:
            for name in scorer_names:
                if name not in r.scores:
                    raise ValueError(f"results.jsonl has no score {name!r} for the case {r.example.id!r}")
        return run


class Runner:
    """Run a task over a dataset and score every output with every scorer.

    ``task`` receives ``example.input`` (or the whole ``Example`` when
    ``pass_example=True``) and returns the output to score. It may be sync or
    async. Sync tasks run in a thread pool, so blocking SDK clients are fine.
    ``trials`` runs every example that many times, all under the one ``concurrency`` cap;
    ``retries`` are extra attempts inside one trial.

    >>> runner = Runner(parse, [ExactMatch(), RegexMatch(r"[a-z ]+")], concurrency=16)
    >>> result = runner.run(dataset)
    >>> print(result.format_summary())
    """

    def __init__(
        self,
        task: Task,
        scorers: Sequence[Scorer] | Scorer,
        *,
        concurrency: int = 8,
        timeout_s: float | None = None,
        retries: int = 0,
        retry_on: tuple[type[BaseException], ...] = (Exception,),
        backoff_s: float = 1.0,
        pass_example: bool = False,
        on_result: Callable[[ExampleResult], None] | None = None,
        name: str | None = None,
        case_threshold: float = DEFAULT_CASE_THRESHOLD,
        required: Sequence[str] = (),
        weights: Mapping[str, float] | None = None,
        trials: int = 1,
    ) -> None:
        scorers = [scorers] if isinstance(scorers, Scorer) else list(scorers)
        if not scorers:
            raise ValueError("Runner needs at least one scorer")
        for s in scorers:
            if not isinstance(s, Scorer):
                raise TypeError(f"{s!r} is not a Scorer: it needs a `name` and a `score(example, output)` method")
        names = [n for s in scorers for n in score_names(s)]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"Scorer names must be unique; duplicated: {sorted(dupes)}")
        self.score_names = names
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if retries < 0:
            raise ValueError("retries must be >= 0")
        if trials < 1:
            raise ValueError(f"trials must be >= 1, got {trials}")

        self.task = task
        self.scorers = scorers
        self.concurrency = concurrency
        self.timeout_s = timeout_s
        self.retries = retries
        self.trials = trials
        self.retry_on = retry_on
        self.backoff_s = backoff_s
        self.pass_example = pass_example
        self.on_result = on_result
        self.name = name or getattr(task, "__name__", type(task).__name__)
        if not 0 <= case_threshold <= 1:
            raise ValueError("case_threshold must be in [0, 1]")
        unknown = (set(required) | set(weights or {})) - set(names)
        if unknown:
            raise ValueError(f"required/weights name unknown scores {sorted(unknown)}; have {names}")
        derived = {n for s in scorers for n in getattr(s, "derived_names", ())}
        self.case_threshold = case_threshold
        self.required = tuple(required)
        # Derived scores (an LLM judge's overall) would count their dimensions twice.
        self.weights = {n: float((weights or {}).get(n, 0.0 if n in derived else 1.0)) for n in names}
        if any(w < 0 for w in self.weights.values()) or not sum(self.weights.values()):
            raise ValueError("weights must be >= 0 and at least one must be positive")
        self._task_is_async = inspect.iscoroutinefunction(task) or inspect.iscoroutinefunction(
            getattr(task, "__call__", None))
        # For evalkit run: called with the result so far, still without trials, before the first task.
        self._on_start: Callable[[RunResult], None] | None = None
        self._stopped = False  # after Ctrl-C: a task can catch its cancellation and go on

    # ---- public API --------------------------------------------------

    def run(self, dataset: Dataset | Iterable[Example]) -> RunResult:
        """Run synchronously. Inside a running event loop (e.g. Jupyter), use ``await arun``."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.arun(dataset))
        raise RuntimeError("Runner.run() called from a running event loop; use `await runner.arun(...)`")

    async def arun(self, dataset: Dataset | Iterable[Example]) -> RunResult:
        if not isinstance(dataset, Dataset):
            dataset = Dataset(dataset)
        run = RunResult(
            results=[],
            scorer_names=list(self.score_names),
            dataset_name=dataset.name,
            dataset_fingerprint=dataset.fingerprint,
            run_id=_new_run_id(),
            started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            duration_s=None,
            config={
                "task": self.name,
                "scorers": list(self.score_names),
                "concurrency": self.concurrency,
                "timeout_s": self.timeout_s,
                "retries": self.retries,
                "trials": self.trials,
                "case_threshold": self.case_threshold,
                "required": list(self.required),
                "weights": self.weights,
            },
            planned_trials=len(dataset) * self.trials,
        )
        if self._on_start:
            self._on_start(run)
        t0 = time.perf_counter()
        sem = asyncio.Semaphore(self.concurrency)

        async def one(ex: Example, trial: int) -> ExampleResult:
            async with sem:
                result = await self._evaluate(ex, trial)
            if self.on_result:
                try:
                    self.on_result(result)
                except Exception:  # a broken progress callback must not kill the run
                    traceback.print_exc()
            return result

        results = await asyncio.gather(*(one(ex, trial) for ex in dataset
                                         for trial in range(1, self.trials + 1)))
        run.results, run.duration_s, run.planned_trials = list(results), time.perf_counter() - t0, None
        return run

    # ---- internals ---------------------------------------------------

    async def _call_task(self, ex: Example) -> Any:
        arg = ex if self.pass_example else ex.input
        if self._task_is_async:
            coro = self.task(arg)
        else:
            coro = asyncio.to_thread(self.task, arg)
        if self.timeout_s is None:
            return await coro
        # Not wait_for: a task that raises TimeoutError itself (an SDK's own timeout)
        # must be reported as that error, not as the runner's timeout.
        task = asyncio.ensure_future(coro)
        done, _ = await asyncio.wait({task}, timeout=self.timeout_s)
        if not done:
            task.cancel()
            raise _RunnerTimeout(f"task exceeded {self.timeout_s}s")
        return task.result()

    async def _evaluate(self, ex: Example, trial: int) -> ExampleResult:
        t0 = time.perf_counter()
        output, error, attempts = None, None, 0
        while True:
            attempts += 1
            try:
                output = await self._call_task(ex)
                error = None
                break
            except _RunnerTimeout as e:
                error = f"TimeoutError: {e}"
                retryable = any(issubclass(TimeoutError, t) for t in self.retry_on)
            except FatalTaskError as e:
                error = f"{type(e).__name__}: {e}"
                retryable = False
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                retryable = isinstance(e, self.retry_on)
            if self._stopped or not retryable or attempts > self.retries:
                break
            await asyncio.sleep(self.backoff_s * 2 ** (attempts - 1))
        if self._stopped:
            raise asyncio.CancelledError
        latency = time.perf_counter() - t0

        if error is not None:
            scores = {n: Score.failed(n, f"task failed: {error}") for n in self.score_names}
        else:
            scored = await asyncio.gather(*(self._score(s, ex, output) for s in self.scorers))
            scores = {sc.name: sc for group in scored for sc in group}
        case_score, case_passed = self._verdict(scores, error)
        return ExampleResult(ex, output, scores, latency, attempts, error, case_score, case_passed, trial)

    def _verdict(self, scores: dict[str, Score], error: str | None) -> tuple[float, bool]:
        """A case passes when its weighted average score meets ``case_threshold``
        and every ``required`` scorer passed on its own."""
        total = sum(self.weights.values())
        case_score = sum(scores[n].value * w for n, w in self.weights.items()) / total
        passed = (error is None and case_score >= self.case_threshold
                  and all(scores[n].passed for n in self.required))
        return case_score, passed

    @staticmethod
    async def _score(scorer: Scorer, ex: Example, output: Any) -> list[Score]:
        """Run one scorer; always returns exactly one Score per declared name."""
        names = score_names(scorer)
        try:
            if _runs_inline(scorer):
                result = scorer.score(ex, output)
            else:  # a sync scorer that may block (e.g. in a sync SDK call): keep it off the loop
                result = await asyncio.to_thread(scorer.score, ex, output)
            if inspect.isawaitable(result):
                result = await result
            return _normalize_scores(result, names)
        except Exception as e:
            return [Score.failed(n, f"scorer error: {type(e).__name__}: {e}") for n in names]


def writable_result(r: ExampleResult) -> ExampleResult:
    """``r``, or a marked copy with text for each value that JSON refuses."""
    if not refused_by_json(r.to_dict()):
        return r
    ex, metadata = r.example, dict(r.example.metadata)
    parts = {"output": r.output, "input": ex.input, "expected": ex.expected, "metadata": metadata,
             **{f"scores.{name}": s.to_dict() for name, s in r.scores.items()}}
    return replace(
        r, output=writable(r.output),
        example=Example(ex.id, writable(ex.input), writable(ex.expected), writable_dict(metadata), ex.tags),
        scores={name: replace(s, reason=writable(s.reason), metadata=writable_dict(s.metadata),
                              error=writable(s.error)) for name, s in r.scores.items()},
        saved_as_text=(*r.saved_as_text, *(name for name, value in parts.items() if refused_by_json(value))))


def result_line(r: ExampleResult) -> str:
    """The line of ``results.jsonl`` for one trial."""
    return json.dumps(writable_result(r).to_dict(), default=str) + "\n"


def replace_file(path: Path, parts: Iterable[str]) -> None:
    """Write a file so that a reader, or a kill at any moment, finds the old text or the new one, never a part."""
    new = path.with_name(path.name + ".tmp")
    try:
        with new.open("w", encoding="utf-8") as f:
            f.writelines(parts)
        os.replace(new, path)
    finally:
        new.unlink(missing_ok=True)


def _error_shape(message: str) -> str:
    """A message with ids, numbers and quoted values blanked, so similar errors group together."""
    shape = re.sub(r"'[^']*'|\"[^\"]*\"", "'…'", message)
    shape = re.sub(r"\b[0-9a-f]{8,}\b|\d+(\.\d+)?", "N", shape)
    return shape[:200]


def _rename(score: Score, name: str) -> Score:
    if score.name == name:
        return score
    return Score(name, score.value, score.passed, score.reason, score.metadata, score.error)


def _normalize_scores(result: Any, names: list[str]) -> list[Score]:
    """Map a scorer's return value onto its declared names, so summaries stay keyed consistently."""
    if isinstance(result, Score):
        if len(names) != 1:
            raise TypeError(f"returned one Score but declares {len(names)} names {names}")
        return [_rename(result, names[0])]
    if isinstance(result, dict):
        by_name = result
    elif isinstance(result, (list, tuple)):
        by_name = {}
        for sc in result:
            if not isinstance(sc, Score):
                raise TypeError(f"returned a list containing {type(sc).__name__}, not Score")
            by_name[sc.name] = sc
    else:
        raise TypeError(f"returned {type(result).__name__}, not Score")
    if len(names) == 1 and len(by_name) == 1 and names[0] not in by_name:
        return [_rename(next(iter(by_name.values())), names[0])]
    extra = set(by_name) - set(names)
    if extra:
        raise TypeError(f"returned undeclared score name(s) {sorted(extra)}; declared {names}")
    out = []
    for n in names:
        sc = by_name.get(n)
        if sc is None:
            out.append(Score.failed(n, "scorer returned no score for this name"))
        elif not isinstance(sc, Score):
            raise TypeError(f"returned {type(sc).__name__} for {n!r}, not Score")
        else:
            out.append(_rename(sc, n))
    return out


def _new_run_id() -> str:
    """UTC timestamp to the millisecond plus a random suffix: unique, and sorts in time order."""
    now = datetime.now(timezone.utc)
    return f"{now:%Y%m%dT%H%M%S}.{now.microsecond // 1000:03d}Z-{uuid.uuid4().hex[:6]}"


def _runs_inline(scorer: Scorer) -> bool:
    """Async scorers and scorers that declare ``blocking = False`` run on the event loop.

    Any other sync scorer is assumed to possibly block and runs in a worker thread.
    """
    if inspect.iscoroutinefunction(scorer.score):
        return True
    return getattr(scorer, "blocking", True) is False
