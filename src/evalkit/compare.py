"""Compare two runs: what changed in the scores, and which cases moved.

Cases are matched by example id. A *regression* is a case that passed a
scorer in the baseline and fails it in the candidate; an *improvement* is the
reverse. Everything is ordered by the candidate's dataset order, so the same
two runs always produce the same comparison.

When a case ran more than once, a scorer's passes are counted over its trials,
and a change counts only when it is larger than chance would explain (see
``trials.change_direction``). The same test on each scorer's total over all
shared cases, the *suite check*, finds a change that is too small to count on
any one case. A change that errored trials explain counts neither way.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from .runner import ExampleResult, RunResult, ScorerSummary
from .trials import change_direction

__all__ = ["CaseChange", "CountChange", "FactChange", "PassCount", "ScorerDelta", "Comparison", "compare_runs",
           "unmatched_facts"]


@dataclass(frozen=True)
class ScorerDelta:
    name: str
    baseline: ScorerSummary | None
    candidate: ScorerSummary | None
    n_regressed: int
    n_improved: int

    @property
    def pass_rate_delta(self) -> float | None:
        if self.baseline is None or self.candidate is None:
            return None
        return self.candidate.pass_rate - self.baseline.pass_rate

    @property
    def mean_delta(self) -> float | None:
        if self.baseline is None or self.candidate is None:
            return None
        return self.candidate.mean - self.baseline.mean


@dataclass(frozen=True)
class PassCount:
    """How many trials passed one scorer in one run, on one case or over several."""

    passed: int = 0
    trials: int = 0
    errored: int = 0  # the task failed, or this scorer's score has an error
    passed_or_errored: int = 0  # not the sum: a judge whose samples partly failed can pass with an error

    def __add__(self, other: PassCount) -> PassCount:
        return PassCount(self.passed + other.passed, self.trials + other.trials,
                         self.errored + other.errored, self.passed_or_errored + other.passed_or_errored)

    def __str__(self) -> str:
        return f"{self.passed}/{self.trials}"


@dataclass(frozen=True)
class CountChange:
    """One scorer's pass count in both runs, on one case or over all shared cases."""

    scorer: str
    baseline: PassCount
    candidate: PassCount
    direction: int  # -1 counts as a regression, 1 as an improvement, 0 as neither
    case: str | None = None  # the example id; None for the total over all shared cases
    errored: bool = False  # large enough to count, but not once errored trials are taken as passes

    @property
    def rate_change(self) -> Fraction:
        """The change in the pass rate, exact, so equal changes sort as equal."""
        return (Fraction(self.candidate.passed, self.candidate.trials)
                - Fraction(self.baseline.passed, self.baseline.trials))

    @property
    def counts(self) -> str:
        return f"{self.baseline} to {self.candidate}"

    def __str__(self) -> str:
        return f"{self.scorer} {'fell' if self.rate_change < 0 else 'rose'} from {self.counts}"


@dataclass(frozen=True)
class CaseChange:
    """One example that changed by enough to count on at least one scorer."""

    id: str
    # One trial from each run that shows the change: for a regression, the first baseline trial that
    # passed one of the scorers and the first candidate trial that failed one; for an improvement, the reverse.
    baseline: ExampleResult
    candidate: ExampleResult
    scorers: tuple[str, ...]  # the scorers that changed in this direction
    counts: tuple[CountChange, ...] = ()  # one per scorer, in the same order


@dataclass(frozen=True)
class FactChange:
    """One run fact in both runs. None: the run did not save it."""

    name: str
    baseline: str | None
    candidate: str | None

    def __str__(self) -> str:
        base, cand = ("not saved" if value is None else repr(value) for value in (self.baseline, self.candidate))
        return f"{self.name} is {base} in the baseline and {cand} in the candidate"


def unmatched_facts(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> list[FactChange]:
    """The facts in the candidate's ``match_facts`` that differ or that a run lacks, from the ``config`` of each run.

    With any, the runs are not comparable: they may have been graded in different ways.
    """
    base, cand = (config.get("run_facts") or {} for config in (baseline, candidate))
    return [FactChange(name, base.get(name), cand.get(name)) for name in candidate.get("match_facts") or ()
            if name not in base or base[name] != cand.get(name)]


@dataclass
class Comparison:
    """What changed between two runs. When they are not ``comparable``, the changes say nothing about the system."""

    baseline: RunResult
    candidate: RunResult
    scorers: dict[str, ScorerDelta]
    regressions: list[CaseChange]
    improvements: list[CaseChange]
    only_in_baseline: list[str] = field(default_factory=list)
    only_in_candidate: list[str] = field(default_factory=list)
    suite: list[CountChange] = field(default_factory=list)  # totals that count, for scorers with no such case
    # Changes that do not count: totals that only errors explain, then cases, largest drop first.
    within_noise: list[CountChange] = field(default_factory=list)

    @property
    def suite_drops(self) -> list[CountChange]:
        return [c for c in self.suite if c.direction < 0]

    @property
    def suite_gains(self) -> list[CountChange]:
        return [c for c in self.suite if c.direction > 0]

    @property
    def repeated(self) -> bool:
        """At least one of the runs has more than one trial per case."""
        return self.baseline.trials > 1 or self.candidate.trials > 1

    @property
    def same_dataset(self) -> bool:
        return self.baseline.dataset_fingerprint == self.candidate.dataset_fingerprint

    @property
    def unmatched_facts(self) -> list[FactChange]:
        return unmatched_facts(self.baseline.config, self.candidate.config)

    @property
    def comparable(self) -> bool:
        return not self.unmatched_facts

    @property
    def changed_facts(self) -> list[FactChange]:
        """The run facts that differ, or that only one of the runs has."""
        base, cand = (run.config.get("run_facts") or {} for run in (self.baseline, self.candidate))
        return [FactChange(name, base.get(name), cand.get(name)) for name in {**cand, **base}
                if base.get(name) != cand.get(name)]

    @property
    def n_shared(self) -> int:
        return self.candidate.n_cases - len(self.only_in_candidate)

    def warnings(self) -> list[str]:
        out = []
        if not self.same_dataset:
            out.append(
                f"The datasets differ (fingerprints {self.baseline.dataset_fingerprint[:12]} vs "
                f"{self.candidate.dataset_fingerprint[:12]}). Case changes cover only the "
                f"{self.n_shared} shared ids; score deltas are over each run's full dataset.")
        if self.only_in_baseline:
            out.append(f"{len(self.only_in_baseline)} case(s) are only in the baseline.")
        if self.only_in_candidate:
            out.append(f"{len(self.only_in_candidate)} case(s) are only in the candidate.")
        if self.baseline.trials != self.candidate.trials:
            n = self.baseline.trials
            out.append(f"The baseline ran {n} trial{'s' if n != 1 else ''} per case and the candidate "
                       f"{self.candidate.trials}, so pass rates are compared in place of pass counts, with the "
                       "margin of the smaller number of trials.")
        # Above one trial per case, a change that errors explain is not a regression.
        caused = [] if self.repeated else [c for c in self.regressions if c.candidate.error is not None
                                           or any(c.candidate.scores[s].error for s in c.scorers)]
        if caused:
            out.append(f"{len(caused)} of {len(self.regressions)} regression(s) are errors, not worse "
                       "answers. Check the Errors section before reading them as quality changes.")
        missing = [d.name for d in self.scorers.values() if d.baseline is None]
        if missing:
            out.append(f"New scorer(s) with no baseline: {', '.join(missing)}.")
        dropped = [d.name for d in self.scorers.values() if d.candidate is None]
        if dropped:
            out.append(f"Scorer(s) missing from the candidate: {', '.join(dropped)}.")
        return out


def compare_runs(baseline: RunResult, candidate: RunResult) -> Comparison:
    base_by_id, cand_by_id = _trials_by_case(baseline), _trials_by_case(candidate)
    shared = [s for s in candidate.scorer_names if s in baseline.scorer_names]

    repeated = baseline.trials > 1 or candidate.trials > 1
    always_pass = _must_always_pass(candidate.config.get("thresholds") or {})

    def change(scorer: str, base: PassCount, cand: PassCount, case: str | None = None) -> CountChange:
        margin = scorer not in always_pass
        direction = change_direction(base.passed, base.trials, cand.passed, cand.trials, margin=margin)
        # With one trial per case an error counts as a failure, and warnings() says so.
        errored = repeated and direction != 0 and direction != change_direction(
            base.passed_or_errored, base.trials, cand.passed_or_errored, cand.trials, margin=margin)
        return CountChange(scorer, base, cand, 0 if errored else direction, case, errored)

    regressions, improvements, within_noise = [], [], []
    regressed = dict.fromkeys(shared, 0)
    improved = dict.fromkeys(shared, 0)
    totals = dict.fromkeys(shared, (PassCount(), PassCount()))
    for id, cand in cand_by_id.items():
        base = base_by_id.get(id)
        if base is None:
            continue
        changes = [change(s, _pass_count(base, s), _pass_count(cand, s), id) for s in shared]
        down = [c for c in changes if c.direction < 0]
        up = [c for c in changes if c.direction > 0]
        for c in down:
            regressed[c.scorer] += 1
        for c in up:
            improved[c.scorer] += 1
        if down:
            names = tuple(c.scorer for c in down)
            regressions.append(CaseChange(id, _first(base, names, passed=True),
                                          _first(cand, names, passed=False), names, tuple(down)))
        if up:
            names = tuple(c.scorer for c in up)
            improvements.append(CaseChange(id, _first(base, names, passed=False),
                                           _first(cand, names, passed=True), names, tuple(up)))
        within_noise += [c for c in changes if c.direction == 0 and c.rate_change]
        for c in changes:
            base_total, cand_total = totals[c.scorer]
            totals[c.scorer] = base_total + c.baseline, cand_total + c.candidate
    # Drops before gains, and the largest first in each. The sort keeps ties in dataset, then scorer order.
    within_noise.sort(key=lambda c: (c.rate_change > 0, -abs(c.rate_change)))

    suite, errored_totals = [], []
    for s, (base_total, cand_total) in totals.items():
        total = change(s, base_total, cand_total)
        if not (total.direction or total.errored):
            continue
        # A case that already counted this way says more than the total does.
        if (regressed if total.rate_change < 0 else improved)[s]:
            continue
        (errored_totals if total.errored else suite).append(total)

    base_summary, cand_summary = baseline.summary(), candidate.summary()
    names = list(candidate.scorer_names) + [s for s in baseline.scorer_names
                                            if s not in candidate.scorer_names]
    deltas = {n: ScorerDelta(n, base_summary.get(n), cand_summary.get(n),
                             regressed.get(n, 0), improved.get(n, 0)) for n in names}
    return Comparison(
        baseline=baseline, candidate=candidate, scorers=deltas,
        regressions=regressions, improvements=improvements,
        only_in_baseline=[id for id in base_by_id if id not in cand_by_id],
        only_in_candidate=[id for id in cand_by_id if id not in base_by_id],
        suite=suite, within_noise=errored_totals + within_noise,
    )


def _trials_by_case(run: RunResult) -> dict[str, list[ExampleResult]]:
    out: dict[str, list[ExampleResult]] = {}
    for r in run.results:
        out.setdefault(r.example.id, []).append(r)
    return out


def _pass_count(trials: Sequence[ExampleResult], scorer: str) -> PassCount:
    passed = [bool(r.scores[scorer].passed) for r in trials]
    errored = [r.error is not None or bool(r.scores[scorer].error) for r in trials]
    return PassCount(sum(passed), len(trials), sum(errored), sum(p or e for p, e in zip(passed, errored)))


def _must_always_pass(thresholds: Mapping[str, float]) -> set[str]:
    """The scorers whose pass rate or pass^k has to be 100%, so that one lost trial matters."""
    out = set()
    for key, minimum in thresholds.items():
        name, _, stat = key.partition(":")
        if name != "case" and stat in ("", "pass_rate", "pass^k") and minimum >= 1:
            out.add(name)
    return out


def _first(trials: Sequence[ExampleResult], scorers: Sequence[str], *, passed: bool) -> ExampleResult:
    """The first trial that passed (or failed) one of ``scorers``."""
    return next(r for r in trials if any(bool(r.scores[s].passed) == passed for s in scorers))
