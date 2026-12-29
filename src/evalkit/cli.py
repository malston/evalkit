"""Command line: ``evalkit run``, ``evalkit compare``, ``evalkit report``, ``evalkit list``.

Exit codes: 0 when every check passes, 1 when a threshold or regression check
fails (or every task errored), 2 for usage and configuration errors.

``evalkit run`` saves each trial as soon as it is graded, since a run can be long and cost money. Until the last
one is there, the run is marked as incomplete. After Ctrl-C evalkit says what is saved, and ends by that signal.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

from . import __version__
from .compare import Comparison, FactChange, compare_runs, unmatched_facts
from .dataset import Dataset, DatasetError
from .report import describe_selection, render_comparison, render_run
from .runner import (DEFAULT_MAX_ERROR_RATE, ExampleResult, Runner, RunResult, replace_file, result_line,
                     writable_result)
from .scorers import score_names
from .spec import Eval, SpecError, _CausedSpecError, _read_facts, _user_frames, load_evals

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2

# The errors whose own words are the whole message.
_USAGE_ERRORS = (SpecError, DatasetError, FileNotFoundError, ValueError)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except _USAGE_ERRORS as e:
        if isinstance(e, _CausedSpecError):
            _print_traceback(e.__cause__)
        print(f"evalkit: error: {e}", file=sys.stderr)
        return EXIT_USAGE


def _print_traceback(error: BaseException) -> None:
    """Print the traceback of ``error``, and of the errors that led to it, without evalkit's own frames."""
    chain = [error]
    for e in chain:
        chain += [prev for prev in (e.__cause__, e.__context__)
                  if prev is not None and all(prev is not c for c in chain)]
        tb = None
        for frame in reversed(_user_frames(e)):
            tb = TracebackType(tb, frame.tb_frame, frame.tb_lasti, frame.tb_lineno)
        e.with_traceback(tb)  # an error class can refuse a plain assignment
    traceback.print_exception(type(error), error, error.__traceback__)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evalkit", description="Run and compare evaluations.")
    p.add_argument("--version", action="version", version=f"evalkit {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run evals from a spec file and save the results")
    run.add_argument("spec", help="eval file or module, optionally with :attr (e.g. evals.py:support)")
    run.add_argument("-e", "--eval", action="append", dest="names", metavar="NAME",
                     help="run only this eval (repeatable)")
    run.add_argument("-o", "--out", default="runs", help="directory for saved runs (default: runs)")
    base = run.add_mutually_exclusive_group()
    base.add_argument("-b", "--baseline", default="latest",
                      help="run directory to compare against, or 'latest' (default) for the "
                           "newest earlier run of the same eval with the same selection of cases, number "
                           "of trials and facts named in match_facts; runs with too many errors are skipped")
    base.add_argument("--no-baseline", action="store_true", help="don't compare")
    run.add_argument("-t", "--tag", action="append", default=[], dest="tags", metavar="TAG",
                     help="only cases with this tag, e.g. --tag quick (repeatable: any of them)")
    run.add_argument("--all-tags", action="store_true",
                     help="with several --tag, require every one instead of any")
    run.add_argument("-x", "--exclude-tag", action="append", default=[], dest="exclude_tags",
                     metavar="TAG", help="skip cases with this tag (repeatable)")
    run.add_argument("-s", "--subset", help="a named subset defined on the Eval (subsets={...})")
    run.add_argument("--limit", type=int, help="only the first N cases")
    run.add_argument("--sample", type=int, help="a seeded random sample of N cases")
    run.add_argument("--seed", type=int, default=0, help="seed for --sample (default: 0)")
    run.add_argument("--trials", type=int, metavar="N",
                     help="run each case N times (default: the eval's trials, normally 1)")
    run.add_argument("-j", "--concurrency", type=int, help="override the eval's concurrency")
    run.add_argument("--fail-under", action="append", default=[], metavar="SCORER=RATE",
                     help="fail if SCORER's pass rate is below RATE, e.g. correct=0.9; SCORER:mean, "
                          "SCORER:pass@k and SCORER:pass^k check those instead (repeatable)")
    run.add_argument("--max-error-rate", type=_rate, metavar="RATE",
                     help="fail when more than RATE of cases (of trials, with --trials) error, e.g. 0.05 or 5%% "
                          "(default: the eval's max_error_rate, normally 5%%)")
    run.add_argument("--fail-on-regression", action="store_true",
                     help="fail if any case regressed against the baseline, or a scorer's total across all "
                          "cases fell by more than chance would explain")
    run.add_argument("-q", "--quiet", action="store_true", help="no progress output")
    run.set_defaults(func=_cmd_run)

    cmp = sub.add_parser("compare", help="compare two saved runs")
    cmp.add_argument("baseline", help="baseline run directory")
    cmp.add_argument("candidate", help="candidate run directory")
    cmp.add_argument("-o", "--output", help="write the Markdown report here instead of stdout")
    cmp.add_argument("--fail-on-regression", action="store_true")
    cmp.set_defaults(func=_cmd_compare)

    rep = sub.add_parser("report", help="print the Markdown report for one saved run")
    rep.add_argument("run_dir")
    rep.set_defaults(func=_cmd_report)

    ls = sub.add_parser("list", help="list the evals in a spec")
    ls.add_argument("spec")
    ls.set_defaults(func=_cmd_list)
    return p


# ---- run -----------------------------------------------------------------

def _rate(text: str) -> float:
    try:
        value = float(text.rstrip("%")) / (100 if text.endswith("%") else 1)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a rate like 0.05 or 5%, got {text!r}") from None
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"rate must be between 0 and 1 (or 0% and 100%), got {text!r}")
    return value


def _parse_thresholds(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        name, sep, value = item.partition("=")
        try:
            rate = float(value.rstrip("%")) / (100 if value.endswith("%") else 1)
        except ValueError:
            rate = -1.0
        if not sep or not name or not 0 <= rate <= 1:
            raise ValueError(f"--fail-under expects SCORER=RATE with RATE in [0, 1] or a %, got {item!r}")
        out[name] = rate
    return out


def _latest_run(ev: Eval, directory: Path, selection: dict, trials: int,
                facts: dict) -> tuple[Path | None, list[str]]:
    """The newest saved run in ``directory`` with the same case selection, trials per case and named
    facts in which a task succeeded, and what to say of the newer runs that only their facts ruled out,
    and of those that are incomplete.

    Matching the selection means a ``--tag quick`` run is compared with the
    last ``--tag quick`` run, not with a run of every case. Runs with
    more errors than their error-rate limit (a missing API key, an outage) are
    skipped, so they never become the baseline for the next comparison.
    A ``run.json`` that can't be read is a setup error: that run could be the baseline.
    """
    if not os.path.isdir(directory):  # Path.is_dir() raises when a folder above can't be read
        return None, []
    passed_over, incomplete = [], 0
    # Run ids start with a UTC timestamp, so name order is time order.
    for run in sorted((p for p in directory.iterdir() if (p / "run.json").is_file()), reverse=True):
        try:
            meta = json.loads((run / "run.json").read_text())
            config = meta.get("config", {})
            same = ((config.get("selection") or {}) == selection
                    and config.get("trials", 1) == trials)  # runs from before trials ran each case once
            incomplete += same and bool(meta.get("incomplete"))
            matches = same and _can_be_baseline(meta)
        except Exception as e:  # files that evalkit did not write can be wrong in any way
            raise SpecError(f"Eval {ev.name!r}: can't read {run / 'run.json'} ({type(e).__name__}: {e})") from None
        if not matches:
            continue
        if not unmatched_facts(config, facts):
            return run, _describe_passed_over(passed_over, facts, "run{s} newer than the baseline", incomplete)
        passed_over.append(config)
    return None, _describe_passed_over(passed_over, facts, "earlier run{s}", incomplete)


def _describe_passed_over(configs: list[dict], facts: dict, which: str, incomplete: int) -> list[str]:
    """How many runs were no baseline only because of their facts, and why, and how many were incomplete."""
    cut = [f"Passed over {incomplete} incomplete run{'s' if incomplete > 1 else ''}."] if incomplete else []
    if not configs:
        return cut
    several = len(configs) > 1
    with_facts = [config["run_facts"] for config in configs if config.get("run_facts")]
    reasons = []
    for name in facts["match_facts"]:
        found = [saved[name] for saved in with_facts if name in saved]
        for word, n in (("differs", sum(value != facts["run_facts"][name] for value in found)),
                        ("is missing", len(with_facts) - len(found))):
            if n:
                reasons.append(f"{name} {word}" + (f" in {n}" if several else ""))
    n_without = len(configs) - len(with_facts)
    if n_without:
        reasons.append(f"{n_without if several else 'it'} saved no run facts")
    return [f"Passed over {len(configs)} {which.format(s='s' if several else '')}: {', '.join(reasons)}.", *cut]


def _can_be_baseline(meta: dict) -> bool:
    """Whether a run with this ``run.json`` has cases, a task that succeeded and errors within its limit.

    An incomplete run has no totals, so it never can.
    """
    n = max((s.get("n", 0) for s in meta.get("summary", {}).values()), default=0)
    if not n or meta.get("n_task_errors", 0) >= n:
        return False
    limit = meta.get("config", {}).get("max_error_rate")
    return limit is None or meta.get("error_rate", 0) <= limit


def _select_cases(ev: Eval, ds, args: argparse.Namespace):
    """Apply --subset, --tag, --exclude-tag, --sample and --limit; return (dataset, selection)."""
    selection: dict = {}
    tags, exclude, match = list(args.tags), list(args.exclude_tags), "all" if args.all_tags else "any"
    if args.subset:
        if args.subset not in ev.subsets:
            have = ", ".join(ev.subsets) or "none defined"
            raise SpecError(f"Eval {ev.name!r} has no subset {args.subset!r} (have: {have})")
        sub = ev.subsets[args.subset]
        tags += list(sub.get("tags", ()))
        exclude += list(sub.get("exclude_tags", ()))
        match = sub.get("match", match)
        selection["subset"] = args.subset
    available = ds.tag_counts
    unknown = sorted(set(tags + exclude) - set(available))
    if unknown:
        have = ", ".join(f"{t} ({n})" for t, n in available.items()) or "no tags"
        raise SpecError(f"Eval {ev.name!r}: no cases are tagged {', '.join(unknown)} (dataset has: {have})")
    if tags:
        ds = ds.tagged(*tags, match=match)
        selection.update(tags=sorted(set(tags)), match=match)
    if exclude:
        ds = ds.untagged(*exclude)
        selection["exclude_tags"] = sorted(set(exclude))
    if args.sample:
        ds = ds.sample(args.sample, seed=args.seed)
        selection.update(sample=args.sample, seed=args.seed)
    if args.limit:
        ds = ds[: args.limit]
        selection["limit"] = args.limit
    if not len(ds):
        raise SpecError(f"Eval {ev.name!r}: the selection {selection} matches no cases")
    return ds, selection


class _Progress:
    def __init__(self, label: str, total: int, enabled: bool) -> None:
        self.label, self.total, self.done = label, total, 0
        self.enabled = enabled and sys.stderr.isatty()
        self.lock = threading.Lock()

    def __call__(self, _result) -> None:
        with self.lock:
            self.done += 1
            if self.enabled:
                print(f"\r  {self.label}: {self.done}/{self.total}", end="", file=sys.stderr, flush=True)

    def close(self) -> None:
        if self.enabled:
            print("\r" + " " * (len(self.label) + 30) + "\r", end="", file=sys.stderr, flush=True)


class _LiveRun:
    """Saves each trial of one eval as soon as it is graded, and stops the run at Ctrl-C.

    evalkit hands ``start`` and the object itself to the ``Runner``. A runner with its own ``arun`` never calls
    ``start``, and then nothing is saved before the end.
    """

    def __init__(self, ev: Eval, folder: Path, progress: _Progress) -> None:
        self.ev, self.folder, self.progress = ev, folder, progress
        self.settings: dict = {}  # what run.json saves beside the settings of the runner
        self.run_dir: Path | None = None
        self.file = self.main = None
        self.failed = False

    def start(self, run: RunResult) -> None:
        run.config.update(self.settings)
        # Where the next bytes of results.jsonl go, and the bytes that are not there yet. What a failed write left
        # of a line is completed before the next line, so only the end of the file can ever be cut off.
        self.unsaved = (0, b"")
        try:
            run_dir = run.save(self.folder)
            self.file = (run_dir / "results.jsonl").open("r+b", buffering=0)
        except OSError as e:
            raise SpecError(_cant_save(self.ev, self.folder, e.strerror)) from None
        self.run_dir, self.main, self.loop = run_dir, asyncio.current_task(), asyncio.get_running_loop()

    def __call__(self, result: ExampleResult) -> None:
        if self.file:
            self.save(result)
        self.progress(result)

    def save(self, result: ExampleResult) -> None:
        try:
            self.unsaved = (self.unsaved[0], self.unsaved[1] + result_line(result).encode())
            self.write()
        except Exception as e:
            if not self.failed:
                self.progress.close()
                print(f"evalkit: can't write {self.run_dir / 'results.jsonl'}: {getattr(e, 'strerror', None) or e}. "
                      "The run goes on, and evalkit saves all its results at the end", file=sys.stderr)
            self.failed = True

    def write(self) -> None:
        while self.unsaved[1]:
            at, data = self.unsaved
            self.file.seek(at)
            n = self.file.write(data)
            self.unsaved = (at + n, data[n:])  # one step: a Ctrl-C before it only writes the same bytes again

    def run(self, runner: Runner, dataset: Dataset) -> RunResult:
        def stop(signum, frame):
            """What asyncio does at Ctrl-C from Python 3.11 on, and no trial is saved, scored or tried again."""
            signal.signal(signal.SIGINT, signal.default_int_handler)  # a second Ctrl-C does not wait for threads
            if self.main is None or self.main.done():
                raise KeyboardInterrupt
            runner._stopped = True
            self.main.add_done_callback(self.say_waiting)
            self.main.cancel()
            self.loop.call_soon_threadsafe(lambda: None)  # wakes the loop

        self.waits = not runner._task_is_async
        # Ctrl-C can be ignored, as in a job that a script starts with &, or an eval file can handle it.
        ours = (threading.current_thread() is threading.main_thread()
                and signal.getsignal(signal.SIGINT) is signal.default_int_handler)
        if ours:
            signal.signal(signal.SIGINT, stop)
        try:
            return runner.run(dataset)
        except asyncio.CancelledError:
            if runner._stopped:
                raise KeyboardInterrupt from None
            raise
        finally:
            if ours:
                signal.signal(signal.SIGINT, signal.default_int_handler)
            self.progress.close()
            if self.file:
                try:
                    self.write()
                except OSError:
                    pass  # said when it first failed
                self.file.close()

    def say_waiting(self, _task) -> None:
        self.progress.close()
        if self.waits:  # Python can't stop a thread
            print("evalkit: stopping; waiting for the tasks that are still running", file=sys.stderr, flush=True)


def _end_by_ctrl_c(run_dir: Path, error: KeyboardInterrupt) -> None:
    """Say what is saved of the run in ``run_dir``, and let ``error`` end Python without its traceback.

    What the files say counts: Ctrl-C can come when they are whole already.
    """
    try:
        run = RunResult.load(run_dir, allow_incomplete=True)
    except Exception:  # a task can move or change the files; the traceback of Ctrl-C then stays
        return
    problem = ""
    if run.incomplete:
        try:
            replace_file(run_dir / "report.md", [render_run(run, max_error_rate=_saved_error_limit(run))])
        except Exception as e:  # half a character in an output can't be written either
            problem = f"; can't write report.md: {getattr(e, 'strerror', None) or e}"
    print(f"evalkit: interrupted: {len(run)} of {run.planned_trials or len(run)} trials saved in {run_dir}{problem}",
          file=sys.stderr)
    show = sys.excepthook
    sys.excepthook = lambda kind, e, tb: None if e is error else show(kind, e, tb)


def _select(evals: list[Eval], names: list[str] | None) -> list[Eval]:
    if not names:
        return evals
    by_name = {e.name: e for e in evals}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise SpecError(f"No eval named {', '.join(missing)}; have {', '.join(by_name)}")
    return [by_name[n] for n in names]


@dataclass(frozen=True)
class _Prepared:
    """One eval, ready to run: everything that can be wrong with its setup is checked."""

    dataset: Dataset
    selection: dict
    runner: Runner
    live: _LiveRun
    folder: Path  # where its runs are saved
    baseline_dir: Path | None
    baseline: RunResult | None
    passed_over: list[str]  # on the runs that are not its baseline because of their facts, or are incomplete


def _prepare(ev: Eval, args: argparse.Namespace) -> _Prepared:
    """Load and select the cases of one eval, build its runner, read its run facts and load its baseline.

    A mistake in the eval's options shows here, before any task runs.
    """
    try:
        ds, selection = _select_cases(ev, ev.load_dataset(), args)
        trials = ev.trials if args.trials is None else args.trials
        folder = Path(args.out) / ev.name
        live = _LiveRun(ev, folder, _Progress(ev.name, len(ds) * trials, not args.quiet))
        runner = ev.runner(concurrency=args.concurrency, trials=trials, on_result=live)
        runner._on_start = live.start
        facts = _read_facts(ev)  # after runner(), in which a subclass of Eval can set up what they say
        live.settings = {
            "eval": ev.name, **facts, **({"selection": selection} if selection else {}),
            "max_error_rate": ev.max_error_rate if args.max_error_rate is None else args.max_error_rate,
            # Saved for later comparisons: a scorer that must always pass has no noise margin.
            "thresholds": {**ev.thresholds, **_parse_thresholds(args.fail_under)}}
        baseline_dir, passed_over = None, []
        if not args.no_baseline:
            baseline_dir, passed_over = (_latest_run(ev, folder, selection, runner.trials, facts)
                                         if args.baseline == "latest" else (Path(args.baseline), []))
        baseline = None if baseline_dir is None else _load_baseline(ev, baseline_dir)
        if args.fail_on_regression and baseline is not None:
            unmatched = unmatched_facts(baseline.config, facts)
            if unmatched:
                raise SpecError(f"Eval {ev.name!r}: {_cannot_check(args.baseline, unmatched)}")
        return _Prepared(ds, selection, runner, live, folder, baseline_dir, baseline, passed_over)
    except (KeyboardInterrupt, *_USAGE_ERRORS):
        raise
    except BaseException as e:  # a loader of the user's can call sys.exit()
        raise _CausedSpecError(f"Eval {ev.name!r}", e) from e


def _cannot_check(baseline: str, unmatched: list[FactChange]) -> str:
    """The setup error for ``--fail-on-regression`` with two runs that are not comparable."""
    return (f"--fail-on-regression can't check against {baseline}, which is not comparable: "
            f"{'; '.join(map(str, unmatched))}")


def _load_baseline(ev: Eval, folder: Path) -> RunResult:
    try:
        return _load_run(folder)
    except SpecError as e:
        raise SpecError(f"Eval {ev.name!r}: {e}") from None


def _load_run(folder: Path, *, allow_incomplete: bool = False) -> RunResult:
    """The run saved in ``folder``, or a setup error that names the folder and says why it can't be read."""
    try:
        run = RunResult.load(folder, allow_incomplete=True)
    except FileNotFoundError as e:
        raise SpecError(str(e)) from None
    except Exception as e:  # files that evalkit did not write can be wrong in any way
        raise SpecError(f"{folder} is not a saved evalkit run ({type(e).__name__}: {e})") from None
    if run.incomplete and not allow_incomplete:
        raise SpecError(f"{folder} is an incomplete run, which can't be compared; 'evalkit report' shows its "
                        "finished trials")
    return run


def _make_folder(ev: Eval, folder: Path) -> None:
    """Make the folder for an eval's runs, so that no run is lost because it can't be saved."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        problem = None if os.access(folder, os.W_OK | os.X_OK) else "Permission denied"
    except OSError as e:
        problem = e.strerror
    if problem:
        raise SpecError(_cant_save(ev, folder, problem))


def _cant_save(ev: Eval, folder: Path, problem: str | None) -> str:
    return f"Eval {ev.name!r}: can't save runs in {folder}: {problem}"


def _cmd_run(args: argparse.Namespace) -> int:
    # Checked before any eval runs: a later eval must not fail on a flag after paid tasks.
    for flag, value in (("--trials", args.trials), ("--limit", args.limit), ("--sample", args.sample)):
        if value is not None and value < 1:
            raise ValueError(f"{flag} must be >= 1, got {value}")
    extra_thresholds = _parse_thresholds(args.fail_under)
    evals = _select(load_evals(args.spec), args.names)
    for ev in evals:
        ev.check_threshold_keys(extra_thresholds)
    prepared = [_prepare(ev, args) for ev in evals]
    for ev, ready in zip(evals, prepared):
        _make_folder(ev, ready.folder)
    try:
        return _run_evals(evals, prepared, args, extra_thresholds)
    except KeyboardInterrupt as e:
        started = [ready.live.run_dir for ready in prepared if ready.live.run_dir]
        if started:
            _end_by_ctrl_c(started[-1], e)
        raise


def _run_evals(evals: list[Eval], prepared: list[_Prepared], args: argparse.Namespace,
               extra_thresholds: dict[str, float]) -> int:
    failed = False
    for ev, ready in zip(evals, prepared):
        result = ready.live.run(ready.runner, ready.dataset)
        result.config.update(ready.live.settings)  # a runner with its own arun() does not have them yet
        if ready.selection:
            print(f"Selection: {describe_selection(ready.selection)} ({len(ready.dataset)} cases)")
        max_error_rate = result.config["max_error_rate"]
        # Errors first: with too many of them, the score thresholds below say nothing.
        problems = result.health(max_error_rate) + ev.check_thresholds(result, extra_thresholds)
        result.results = [writable_result(r) for r in result.results]
        run_dir = result.save(ready.folder)

        print(result.format_summary())
        for g in result.error_groups()[:3]:
            print(f"  error x{g.count} in {g.source}: {g.message[:150]}")
        as_text = [r.saved_as_text for r in result.results if r.saved_as_text]
        if as_text:
            print(f"{len(as_text)} trial{'s have' if len(as_text) > 1 else ' has'} a value that can't be written as "
                  f"JSON and was saved as text: {', '.join(dict.fromkeys(p for places in as_text for p in places))}")
        passed_over = "\n\n".join(ready.passed_over)
        if ready.baseline is not None:
            comparison = compare_runs(ready.baseline, result)
            if args.fail_on_regression:
                problems = [*problems, *_regression_problems(comparison)]
            report = render_comparison(comparison, threshold_problems=problems,
                                       max_error_rate=max_error_rate, passed_over=passed_over)
            if comparison.comparable:
                n_reg, n_imp = len(comparison.regressions), len(comparison.improvements)
                print(f"vs {ready.baseline_dir.name}: {n_imp} improved, {n_reg} regressed")
                for change in comparison.suite:
                    print(f"  {change} across all cases")
                for d in comparison.scorers.values():
                    if d.pass_rate_delta:
                        print(f"  {d.name}: {d.pass_rate_delta * 100:+.1f} pts")
            else:
                print(f"vs {ready.baseline_dir.name}: not comparable")
                for fact in comparison.unmatched_facts:
                    print(f"  {fact}")
        else:
            report = render_run(result, threshold_problems=problems, max_error_rate=max_error_rate,
                                passed_over=passed_over)
            if args.baseline == "latest" and not args.no_baseline:
                print("No previous run to compare against; this run is now the baseline."
                      if _can_be_baseline(result.to_dict()) else
                      "No previous run to compare against. This run had too many errors to become the baseline.")
        for line in ready.passed_over:
            print(line)
        replace_file(run_dir / "report.md", [report])
        print(f"Report: {run_dir / 'report.md'}")

        if problems:
            failed = True
            for p in problems:
                print(f"FAIL {ev.name}: {p}", file=sys.stderr)
        print()
    return EXIT_FAIL if failed else EXIT_OK


def _regression_problems(comparison: Comparison) -> list[str]:
    """What ``--fail-on-regression`` fails a run for: the cases that regressed, then each total that fell."""
    against, n = f"against {comparison.baseline.run_id}", len(comparison.regressions)
    return [*([f"{n} case(s) regressed {against}"] if n else []),
            *(f"{drop} across all cases {against}" for drop in comparison.suite_drops)]


# ---- other commands ------------------------------------------------------

def _saved_error_limit(run: RunResult) -> float:
    """The error limit ``evalkit run`` saved with this run. Runs made in Python and old runs have none."""
    return run.config.get("max_error_rate", DEFAULT_MAX_ERROR_RATE)


def _cmd_compare(args: argparse.Namespace) -> int:
    comparison = compare_runs(_load_run(Path(args.baseline)), _load_run(Path(args.candidate)))
    problems = _regression_problems(comparison) if args.fail_on_regression and comparison.comparable else []
    report = render_comparison(comparison, threshold_problems=problems,
                               max_error_rate=_saved_error_limit(comparison.candidate))
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"Report: {args.output}")
    else:
        print(report, end="")
    if args.fail_on_regression and not comparison.comparable:
        raise SpecError(_cannot_check(args.baseline, comparison.unmatched_facts))
    return EXIT_FAIL if problems else EXIT_OK


def _cmd_report(args: argparse.Namespace) -> int:
    run = _load_run(Path(args.run_dir), allow_incomplete=True)
    print(render_run(run, max_error_rate=_saved_error_limit(run)), end="")
    return EXIT_OK


def _cmd_list(args: argparse.Namespace) -> int:
    for ev in load_evals(args.spec):
        scorers = ", ".join(n for s in ev.scorers for n in score_names(s))
        print(f"{ev.name}: {ev.description or ''}".rstrip(": ") + f"  [scorers: {scorers}]")
        try:
            ds = ev.load_dataset()
        except (Exception, SystemExit) as e:  # listing shouldn't fail on one bad dataset
            print(f"  dataset: error: {e}")
            continue
        tags = ", ".join(f"{t} ({n})" for t, n in ds.tag_counts.items()) or "none"
        print(f"  cases: {len(ds)}; tags: {tags}")
        for name, sub in ev.subsets.items():
            print(f"  subset {name}: {describe_selection(_subset_selection(sub))}")
    return EXIT_OK


def _subset_selection(sub) -> dict:
    out = {}
    if sub.get("tags"):
        out.update(tags=sorted(sub["tags"]), match=sub.get("match", "any"))
    if sub.get("exclude_tags"):
        out["exclude_tags"] = sorted(sub["exclude_tags"])
    return out


if __name__ == "__main__":
    sys.exit(main())
