"""Markdown reports for a single run and for a comparison of two runs.

A comparison leads with the verdict, then the numbers, then the specific cases
to look at, so a reader knows within a few lines whether a change helped. A
report on one run has no verdict; failed checks and warnings come first.
Output is deterministic: the same runs always render the same text.
"""
from __future__ import annotations

import json
from typing import Any

from .compare import CaseChange, Comparison, CountChange, FactChange
from .dataset import writable
from .runner import DEFAULT_MAX_ERROR_RATE, ExampleResult, RunResult

__all__ = ["render_run", "render_comparison", "describe_selection"]

MAX_CASES = 25
CELL = 80


def _cell(value: Any, width: int | None = CELL) -> str:
    """One table cell: compact, single-line, pipe-safe, truncated unless ``width`` is None."""
    value = writable(value)  # the text that results.jsonl has for it
    if value is None:
        text = ""
    elif isinstance(value, str):
        # Make newlines, tabs and stray whitespace visible without escaping quotes.
        text = value.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    if width is not None and len(text) > width:
        text = text[: width - 1] + "…"
    return "`" + text.replace("|", "\\|").replace("`", "'") + "`" if text else ""


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _pts(delta: float | None) -> str:
    if delta is None:
        return "n/a"
    pts = delta * 100
    if abs(pts) < 0.05:
        return "0.0"
    return f"{'+' if pts > 0 else '−'}{abs(pts):.1f}"


def describe_selection(selection: dict) -> str:
    """A readable description of a run's case selection, e.g. "tagged quick"."""
    parts = []
    if "subset" in selection:
        parts.append(f"subset {selection['subset']}")
    if "tags" in selection:
        joiner = " and " if selection.get("match") == "all" else " or "
        parts.append("tagged " + joiner.join(selection["tags"]))
    if "exclude_tags" in selection:
        parts.append("not " + " or ".join(selection["exclude_tags"]))
    if "sample" in selection:
        parts.append(f"sample {selection['sample']} (seed {selection['seed']})")
    if "limit" in selection:
        parts.append(f"first {selection['limit']}")
    return ", ".join(parts)


def _size(r: RunResult) -> str:
    if r.incomplete:
        return f"{len(r)} of {r.planned_trials} trials"
    return f"{r.n_cases} cases, {r.trials} trials each ({len(r)} trials)" if r.trials > 1 else f"{len(r)} cases"


def _header(r: RunResult) -> list[str]:
    lat = r.latency()
    lat_text = f", p50 {lat['p50']:.2f}s, p95 {lat['p95']:.2f}s" if lat else ""
    duration = "" if r.incomplete else f", {r.duration_s:.1f}s"
    selection = r.config.get("selection")
    return [
        f"- **Run:** `{r.run_id}` ({r.started_at}{duration}{lat_text})",
        f"- **Dataset:** {r.dataset_name}, {_size(r)}, fingerprint `{r.dataset_fingerprint[:12]}`",
        *([f"- **Selection:** {describe_selection(selection)}"] if selection else []),
        f"- **{r.unit.capitalize()}s passed:** {_passed(r)}, rule: {r.case_rule()}",
        f"- **Errors:** {len(r.errored_cases)} {r.unit}s ({r.error_rate:.1%}); "
        f"{len(r.errors)} in the task, {len(r.errored_cases) - len(r.errors)} in scorers",
    ]


def _failure_rows(rows: list[ExampleResult], scorer: str, show_trial: bool) -> list[str]:
    out = ["| id | trial | input | expected | output | reason |", "|---|---:|---|---|---|---|"] if show_trial \
        else ["| id | input | expected | output | reason |", "|---|---|---|---|---|"]
    for r in rows[:MAX_CASES]:
        s = r.scores[scorer]
        trial = f"{r.trial} | " if show_trial else ""
        out.append(f"| {_cell(r.example.id, 30)} | {trial}{_cell(r.example.input, 60)} | "
                   f"{_cell(r.example.expected, 30)} | {_cell(r.error or r.output, 40)} | "
                   f"{_cell(s.reason, 60)} |")
    if len(rows) > MAX_CASES:
        out.append(f"\n_…and {len(rows) - MAX_CASES} more in results.jsonl._")
    return out


def _error_banner(r: RunResult, max_error_rate: float) -> list[str]:
    if not r.results or not r.errored_cases:
        return []
    # Checked first: at a 100% limit the within-limit line would contradict the failed run.
    if r.every_task_failed:
        return [f"> ⚠ **Don't trust these scores yet.** Every task failed: {len(r)} of {len(r)} {r.unit}s "
                f"({r.error_rate:.1%}) had errors, so there are no scores to read. "
                "See **Errors** below.", ""]
    if r.error_rate > max_error_rate:
        return [f"> ⚠ **Don't trust these scores yet.** {len(r.errored_cases)} of {len(r)} {r.unit}s "
                f"({r.error_rate:.1%}) had errors, above the {max_error_rate:.0%} limit. So "
                "many errors often share one cause, such as an expired key or a bug in the task or a "
                "scorer. Find it before you use the scores. See **Errors** below.", ""]
    return [f"_{len(r.errored_cases)} of {len(r)} {r.unit}s ({r.error_rate:.1%}) had errors; "
            f"within the {max_error_rate:.0%} limit. See **Errors** below._", ""]


def _error_section(r: RunResult) -> list[str]:
    groups = r.error_groups()
    if not groups:
        return []
    intro = ("Grouped by where they happened and what they say. A task error zeroes every score "
             f"for its {r.unit} and a scorer error zeroes that scorer's score, but a judge whose samples "
             "partly failed keeps the average of the samples that worked.")
    lines = ["", f"## Errors ({len(r.errored_cases)} {r.unit}s)", "", intro, "",
             f"| {r.unit}s | where | error | example ids |", "|---:|---|---|---|"]
    for g in groups[:MAX_CASES]:
        ids = ", ".join(g.example_ids) + (" …" if g.more_ids else "")
        lines.append(f"| {g.count} | {g.source} | {_cell(g.message, 120)} | {_cell(ids, 60)} |")
    if len(groups) > MAX_CASES:
        lines.append(f"\n_…and {len(groups) - MAX_CASES} more kinds of error in results.jsonl._")
    return lines


def _scorer_warnings(r: RunResult) -> list[str]:
    """Scorers that failed every trial whose task ran. A task error zeroes every score,
    so those trials say nothing about the scorer and are left out."""
    ran = [x for x in r.results if x.error is None]
    if not ran:
        return []
    return [f"{name} failed all {len(ran)} {r.unit}s whose task ran: possible scorer bug. Check the scorer "
            "before reading its pass rate as answer quality."
            for name in r.scorer_names if not any(x.scores[name].passed for x in ran)]


def _passing_case_failures(r: RunResult) -> list[str]:
    """One line per scorer that fails trials whose verdict passes, which "Still failing" leaves out."""
    lines = []
    for name in r.scorer_names:
        n = sum(1 for x in r.results if x.passed and not x.scores[name].passed)
        if n:
            lines.append(f"- {name}: fails {n} {r.unit}{'s' if n != 1 else ''} "
                         f"that pass{'es' if n == 1 else ''} overall")
    return lines


def _problems(problems: list[str] | None) -> list[str]:
    if not problems:
        return []
    return ["**FAIL.** Checks that failed:", *[f"- {p}" for p in problems], ""]


def render_run(result: RunResult, *, title: str | None = None,
               threshold_problems: list[str] | None = None,
               max_error_rate: float = DEFAULT_MAX_ERROR_RATE, passed_over: str = "") -> str:
    """The report on one run. ``passed_over`` says which earlier runs could not be its baseline."""
    name = title or result.config.get("eval") or result.config.get("task") or result.dataset_name
    lines = [f"# Eval report: {name}", "", *_results(result, threshold_problems, max_error_rate, passed_over)]
    return "\n".join(lines) + "\n"


def _results(result: RunResult, threshold_problems: list[str] | None, max_error_rate: float,
             passed_over: str) -> list[str]:
    """Everything that a report says about one run on its own."""
    lines = [f"**Incomplete: {len(result)} of {result.planned_trials} trials finished.**", ""] if result.incomplete else []
    lines += [*_problems(threshold_problems), *_error_banner(result, max_error_rate)]
    warnings = _scorer_warnings(result)
    if warnings:
        lines += [*(f"> ⚠ {w}" for w in warnings), ""]
    if passed_over:
        lines += [passed_over, ""]
    lines += [*_header(result), "", "## Scores", ""]
    if result.trials > 1 and not result.incomplete:  # pass@k and pass^k need every trial
        lines += _trial_scores(result)
    else:
        lines += ["| scorer | pass rate | mean | passed | scorer errors |", "|---|---:|---:|---:|---:|"]
        for s in result.summary().values():
            lines.append(f"| {s.name} | {_pct(s.pass_rate)} | {_pct(s.mean)} | "
                         f"{s.n_passed}/{s.n} | {s.n_scorer_errors} |")
    if result.trials > 1:
        lines += _case_table(result)
    lines += _tag_table(result)
    lines += _error_section(result)
    for scorer in result.scorer_names:
        failed = [r for r in result.failures(scorer) if r.error is None]
        if failed:
            repeated = result.trials > 1
            count = f"{len(failed)} trials" if repeated else f"{len(failed)}"
            lines += ["", f"## Failing `{scorer}` ({count})", "", *_failure_rows(failed, scorer, repeated)]
    return lines


_RATES_MEANING = ("pass@k is the share of cases that passed at least one trial, "
                  "pass^k the share that passed every trial.")


def _trial_scores(result: RunResult) -> list[str]:
    """The Scores table when cases ran more than once: pass@k and pass^k, and a row for the verdict."""
    lines = ["| scorer | pass rate | pass@k | pass^k | mean | passed | scorer errors |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for s in result.summary().values():
        rates = result.trial_rates(s.name)
        lines.append(f"| {s.name} | {_pct(s.pass_rate)} | {_pct(rates.pass_at_k)} | {_pct(rates.pass_hat_k)} | "
                     f"{_pct(s.mean)} | {s.n_passed}/{s.n} | {s.n_scorer_errors} |")
    rates = result.trial_rates()
    lines.append(f"| case verdict | {_pct(result.case_pass_rate)} | {_pct(rates.pass_at_k)} | "
                 f"{_pct(rates.pass_hat_k)} | | {sum(r.passed for r in result.results)}/{len(result)} | |")
    lines.append(f"\n_k = {result.trials}, the trials per case. {_RATES_MEANING}_")
    return lines


def _case_table(result: RunResult) -> list[str]:
    """How many trials each case passed, fewest first."""
    cases = result.fewest_passes_first()
    by_scorer = [result.passes_by_case(name) for name in result.scorer_names]
    lines = ["", "## Trials passed per case", "",
             "| id | case verdict | " + " | ".join(result.scorer_names) + " |",
             "|---|---:|" + "---:|" * len(by_scorer)]
    for id, verdict in cases[:MAX_CASES]:
        counts = [verdict, *(passes[id] for passes in by_scorer)]
        lines.append(f"| {_cell(id, 30)} | " + " | ".join(f"{passes}/{n}" for passes, n in counts) + " |")
    if len(cases) > MAX_CASES:
        lines.append(f"\n_…and {len(cases) - MAX_CASES} more in results.jsonl._")
    return lines


def _tag_table(result: RunResult, baseline: RunResult | None = None) -> list[str]:
    """Pass rate per tag and scorer; with a baseline, the change in points next to each."""
    by_tag = result.by_tag()
    if not by_tag:
        return []
    base = baseline.by_tag() if baseline else {}
    names = result.scorer_names
    lines = ["", "## By tag", "", f"| tag | {result.unit}s | " + " | ".join(names) + " |",
             "|---|---:|" + "---:|" * len(names)]
    for tag, summary in by_tag.items():
        cells = []
        for n in names:
            cell = _pct(summary[n].pass_rate)
            if tag in base and n in base[tag]:
                cell += f" ({_pts(summary[n].pass_rate - base[tag][n].pass_rate)})"
            cells.append(cell)
        n_results = next(iter(summary.values())).n
        lines.append(f"| {tag} | {n_results} | " + " | ".join(cells) + " |")
    if base:
        lines.append("\n_Pass rates, with the change in points from the baseline._")
    return lines


def _change_rows(changes: list[CaseChange], repeated: bool) -> list[str]:
    """One row per case, with the counts of each scorer when cases ran more than once."""
    out = [f"| id | {'trials passed' if repeated else 'scorer(s)'} | input | expected | baseline output | "
           "candidate output | candidate reason |",
           "|---|---|---|---|---|---|---|"]
    for c in changes[:MAX_CASES]:
        reason = "; ".join(c.candidate.scores[s].reason for s in c.scorers if c.candidate.scores[s].reason)
        moved = [f"{x.scorer} {x.counts}" for x in c.counts] if repeated else c.scorers
        out.append(
            f"| {_cell(c.id, 30)} | {', '.join(moved)} | {_cell(c.candidate.example.input, 50)} | "
            f"{_cell(c.candidate.example.expected, 25)} | {_cell(c.baseline.error or c.baseline.output, 30)} | "
            f"{_cell(c.candidate.error or c.candidate.output, 30)} | {_cell(reason, 50)} |")
    if len(changes) > MAX_CASES:
        out.append(f"\n_…and {len(changes) - MAX_CASES} more._")
    return out


def _verdict(cmp: Comparison, checks_failed: bool) -> str:
    n_reg, n_imp = len(cmp.regressions), len(cmp.improvements)
    worse, better = n_reg or cmp.suite_drops, n_imp or cmp.suite_gains
    if not worse and not better:
        if not cmp.repeated:
            return "**No change.** Every shared case has the same verdict on every scorer."
        compared = "pass count" if cmp.baseline.trials == cmp.candidate.trials else "pass rate"
        if not cmp.within_noise:
            return f"**No change.** Every shared case has the same {compared} on every scorer."
        return (f"**Within noise.** Some {compared}s changed, none by enough to count."
                + (" The run still fails its checks." if checks_failed else ""))

    parts = ["**Mixed.**" if worse and better else "**Worse.**" if worse else "**Better.**"]
    if n_reg and n_imp:
        parts.append(f"{n_imp} case(s) improved and {n_reg} regressed.")
    elif n_reg:
        parts.append(f"{n_reg} case(s) regressed{'' if better else ' and none improved'}.")
    elif n_imp:
        parts.append(f"{n_imp} case(s) improved{'' if worse else ' and none regressed'}.")
    if cmp.suite:
        totals = " and ".join(str(c) for c in cmp.suite_drops + cmp.suite_gains)
        no_case = [word for word, n, total in (("regressed", n_reg, cmp.suite_drops),
                                               ("improved", n_imp, cmp.suite_gains)) if total and not n]
        parts.append(f"No single case {' or '.join(no_case)}, but across all cases {totals}." if no_case
                     else f"Across all cases, {totals}.")
    if worse and better:
        parts.append("Review the regressions before shipping.")
    return " ".join(parts)


def _comparison_scores(cmp: Comparison) -> list[str]:
    """The Scores table; when cases ran more than once, with pass@k and pass^k for both runs."""
    b, c = cmp.baseline, cmp.candidate

    def rates(scorer: str | None) -> str:
        if not cmp.repeated:
            return ""
        base, cand = (r.trial_rates(scorer) if scorer is None or scorer in r.scorer_names else None
                      for r in (b, c))
        return (f"{_pct(base and base.pass_at_k)} | {_pct(cand and cand.pass_at_k)} | "
                f"{_pct(base and base.pass_hat_k)} | {_pct(cand and cand.pass_hat_k)} | ")

    k_columns = ("baseline pass@k | candidate pass@k | baseline pass^k | candidate pass^k | "
                 if cmp.repeated else "")
    lines = [f"| scorer | baseline | candidate | Δ pts | {k_columns}regressed | improved |",
             "|---|" + "---:|" * (9 if cmp.repeated else 5)]
    for d in cmp.scorers.values():
        lines.append(
            f"| {d.name} | {_pct(d.baseline and d.baseline.pass_rate)} | "
            f"{_pct(d.candidate and d.candidate.pass_rate)} | {_pts(d.pass_rate_delta)} | "
            f"{rates(d.name)}{d.n_regressed} | {d.n_improved} |")
    verdict = "case verdict" if cmp.repeated else "cases passed"
    lines.append(f"| {verdict} ({c.case_rule()}) | {_pct(b.case_pass_rate)} | {_pct(c.case_pass_rate)} | "
                 f"{_pts(c.case_pass_rate - b.case_pass_rate)} | {rates(None)}| |")
    if not cmp.repeated:
        return [*lines, "", "_Pass rates. Δ is in percentage points._"]
    k = f"k = {c.trials}, the trials per case." if b.trials == c.trials else (
        f"k is each run's own trials per case, {b.trials} in the baseline and {c.trials} in the candidate, so "
        "their pass@k and pass^k are not like for like.")
    return [*lines, "", "_Pass rates over all trials. Δ is in percentage points. The last two columns count "
            "cases._", "", f"_{k} {_RATES_MEANING}_"]


def _errored_trials(change: CountChange) -> str:
    """How many trials errored, for a change that only they explain."""
    base, cand = change.baseline.errored, change.candidate.errored
    n = base or cand
    text = f"{n} trial{'s' if n != 1 else ''} errored"
    if base:
        text += " in the baseline" + (f" and {cand} in the candidate" if cand else "")
    return text


def _within_noise_section(changes: list[CountChange]) -> list[str]:
    if not changes:
        return []
    lines = ["", f"## Moved within noise ({len(changes)})", "",
             "Pass counts that changed by too little to count, or only because trials errored. "
             "Largest drops first.", "",
             "| id | scorer | trials passed |", "|---|---|---|"]
    for c in changes[:MAX_CASES]:
        id = "all shared cases" if c.case is None else _cell(c.case, 30)
        lines.append(f"| {id} | {c.scorer} | {c.counts}{f': {_errored_trials(c)}' if c.errored else ''} |")
    if len(changes) > MAX_CASES:
        lines.append(f"\n_…and {len(changes) - MAX_CASES} more in results.jsonl._")
    return lines


def _still_failing_section(cmp: Comparison) -> list[str]:
    c = cmp.candidate
    regressed = {x.id for x in cmp.regressions}
    failed: dict[str, list[ExampleResult]] = {}
    for r in c.results:
        if not r.passed and r.example.id not in regressed:
            failed.setdefault(r.example.id, []).append(r)
    if not failed:
        return []
    lines = ["", f"## Still failing ({len(failed)})", ""]
    if cmp.repeated:
        lines += ["Cases whose verdict failed at least one trial in the candidate and that did not just "
                  "regress.", "", "| id | trials failed | failing scorer(s) | candidate output |", "|---|---:|---|---|"]
    else:
        lines += ["Cases that fail in the candidate and did not just regress, so likely known issues.",
                  "", "| id | failing scorer(s) | candidate output |", "|---|---|---|"]
    n_trials = c.passes_by_case()
    for id, trials in list(failed.items())[:MAX_CASES]:
        count = f"{len(trials)}/{n_trials[id][1]} | " if cmp.repeated else ""
        first = trials[0]
        lines.append(f"| {_cell(id, 30)} | {count}{_why_failed(trials, c.scorer_names)} | "
                     f"{_cell(first.error or first.output, 50)} |")
    if len(failed) > MAX_CASES:
        lines.append(f"\n_…and {len(failed) - MAX_CASES} more._")
    return lines


def _why_failed(trials: list[ExampleResult], scorer_names: list[str]) -> str:
    """The scorers that failed any of ``trials``, whose verdicts all failed. A task error zeroes every
    score, so it is named in place of the scorers."""
    task_error, low_average = "task error", "average below threshold"
    found: set[str] = set()
    for r in trials:
        failing = [task_error] if r.error is not None else [s for s in scorer_names if not r.scores[s].passed]
        found.update(failing or [low_average])
    return ", ".join(name for name in (*scorer_names, task_error, low_average) if name in found)


def _fact_table(facts: list[FactChange]) -> list[str]:
    """One row per run fact, with both values in full: two hashes can differ in the last character only."""
    def value(text: str | None) -> str:
        return "not saved" if text is None else _cell(text, None) or "empty"
    return ["| fact | baseline | candidate |", "|---|---|---|",
            *(f"| {_cell(f.name, None)} | {value(f.baseline)} | {value(f.candidate)} |" for f in facts)]


def _moved_intro(moved: str, before: str, after: str) -> str:
    return (f"A scorer {moved} more trials than chance would explain, or any trial if it must always pass. The "
            f"outputs are from the first baseline trial that {before} and the first candidate trial that {after}.")


def _passed(r: RunResult) -> str:
    return f"{sum(x.passed for x in r.results)} of {len(r)} ({r.case_pass_rate:.1%})"


def render_comparison(cmp: Comparison, *, title: str | None = None,
                      threshold_problems: list[str] | None = None,
                      max_error_rate: float = DEFAULT_MAX_ERROR_RATE, passed_over: str = "") -> str:
    """The report on two runs. ``passed_over`` says which newer runs could not be the baseline."""
    b, c = cmp.baseline, cmp.candidate
    unit = "trial" if cmp.repeated else "case"
    b_name = b.config.get("eval") or b.config.get("task") or b.run_id
    c_name = c.config.get("eval") or c.config.get("task") or c.run_id
    heading = f"# Eval comparison: {title or c_name}"
    if not cmp.comparable:
        lines = [heading, "", "**Not comparable.** These run facts must be equal in both runs, and they are not:", "",
                 *_fact_table(cmp.unmatched_facts), "",
                 f"So there is no verdict against the baseline, `{b.run_id}`. The rest is about the candidate alone.",
                 "", *_results(c, threshold_problems, max_error_rate, passed_over)]
        return "\n".join(lines) + "\n"
    lines = [heading, "", _verdict(cmp, bool(threshold_problems)), "",
             *_problems(threshold_problems), *_error_banner(c, max_error_rate)]
    warnings = cmp.warnings() + _scorer_warnings(c)
    for w in warnings:
        lines.append(f"> ⚠ {w}")
    if warnings:
        lines.append("")
    if passed_over:
        lines += [passed_over, ""]
    lines += [
        "| | baseline | candidate |", "|---|---|---|",
        f"| eval | {b_name} | {c_name} |",
        f"| run | `{b.run_id}` | `{c.run_id}` |",
        f"| cases | {_size(b)} | {_size(c)} |" if cmp.repeated else f"| cases | {len(b)} | {len(c)} |",
        f"| selection | {describe_selection(b.config.get('selection') or {}) or 'all'} | "
        f"{describe_selection(c.config.get('selection') or {}) or 'all'} |",
        *([f"| trials passed | {_passed(b)} | {_passed(c)} |"] if cmp.repeated else []),
        f"| {unit}s with errors | {len(b.errored_cases)} ({b.error_rate:.1%}) | "
        f"{len(c.errored_cases)} ({c.error_rate:.1%}) |",
        f"| duration | {b.duration_s:.1f}s | {c.duration_s:.1f}s |",
        *(["", "## What changed since the baseline", "", *_fact_table(cmp.changed_facts)] if cmp.changed_facts else []),
        "", "## Scores", "",
        *_comparison_scores(cmp),
    ]
    passing_failures = _passing_case_failures(c)
    if passing_failures:
        lines += ["", f"Scorers that fail {c.unit}s whose verdict passes:", "", *passing_failures]
    lines += _tag_table(c, b)
    if cmp.regressions:
        intro = _moved_intro("lost", "passed", "failed") if cmp.repeated else "Passed in the baseline, fail now."
        lines += ["", f"## Regressions ({len(cmp.regressions)})", "", intro, "",
                  *_change_rows(cmp.regressions, cmp.repeated)]
    if cmp.improvements:
        intro = _moved_intro("gained", "failed", "passed") if cmp.repeated else "Failed in the baseline, pass now."
        lines += ["", f"## Improvements ({len(cmp.improvements)})", "", intro, "",
                  *_change_rows(cmp.improvements, cmp.repeated)]
    lines += _within_noise_section(cmp.within_noise)
    lines += _still_failing_section(cmp)
    lines += _error_section(c)
    return "\n".join(lines) + "\n"
