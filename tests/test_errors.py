"""Errors: one bad case never stops a run, and a run with too many errors says so."""
import asyncio
import dataclasses
import json
import re
import textwrap

import pytest

from evalkit import (Dataset, Example, ExactMatch, LLMJudge, CORRECTNESS, Runner, RunResult, compare_runs,
                     render_comparison, render_run, scorer)
from evalkit.cli import main


def make_ds(n=100):
    return Dataset([Example(id=f"c{i:03d}", input=i, expected=str(i)) for i in range(n)])


def flaky_task(bad):
    """Times out on the inputs in `bad`, answers correctly otherwise."""
    async def task(x):
        if x in bad:
            await asyncio.sleep(5)
        return str(x)
    return task


def test_a_timeout_at_case_47_is_recorded_scored_zero_and_the_run_continues():
    res = Runner(flaky_task({47}), ExactMatch(), timeout_s=0.05).run(make_ds())
    assert len(res) == 100
    bad = res.results[47]
    assert "TimeoutError" in bad.error and bad.scores["exact_match"].value == 0.0
    assert res.summary()["exact_match"].n_passed == 99
    assert res.error_rate == 0.01 and res.health() == []


def test_error_rate_over_5_percent_is_flagged_with_the_most_common_error():
    res = Runner(flaky_task(set(range(6))), ExactMatch(), timeout_s=0.05).run(make_ds())
    assert res.error_rate == 0.06
    (problem,) = res.health()
    assert "6 of 100 cases (6.0%) had errors, above the 5% limit" in problem
    assert "Most common (6 cases, task): TimeoutError" in problem
    assert res.health(max_error_rate=0.10) == []


def test_scorer_crashes_count_and_group_by_message():
    @scorer
    def fragile(example, output):
        if int(output) % 10 == 0:
            raise KeyError(f"missing field 'label' in row {output}")
        return True

    res = Runner(str, [ExactMatch(), fragile]).run(make_ds(50))
    assert len(res.errors) == 0 and len(res.errored_cases) == 5
    (group,) = res.error_groups()  # same error shape despite different numbers
    assert group.source == "fragile" and group.count == 5
    assert group.example_ids == ("c000", "c010", "c020", "c030", "c040")


def three_task_errors_and_one_scorer_error():
    """Six cases with different counts of each kind of error, so that neither can stand in for the other."""
    def task(x):
        if x < 3:
            raise ValueError("bad input")
        return str(x)

    @scorer
    def fragile(example, output):
        if output == "3":
            raise KeyError("label")
        return True
    return Runner(task, fragile).run(make_ds(6))


def test_the_report_counts_task_and_scorer_errors_apart():
    lines = render_run(three_task_errors_and_one_scorer_error()).splitlines()
    assert [line for line in lines if line.startswith("- **Errors:**")] == [
        "- **Errors:** 4 cases (66.7%); 3 in the task, 1 in scorers"]


def test_the_summary_counts_only_task_errors_as_task_errors():
    first = three_task_errors_and_one_scorer_error().format_summary().splitlines()[0]
    assert re.fullmatch(r"Run \S+ on 'dataset' \(6 examples, \d+\.\ds, 4 with errors \(66\.7%\), 3 task errors\)", first)


def test_a_saved_run_counts_task_errors_and_all_errored_cases(tmp_path):
    saved = json.loads((three_task_errors_and_one_scorer_error().save(tmp_path) / "run.json").read_text())
    assert {k: saved[k] for k in ("n_task_errors", "n_errored_cases")} == {"n_task_errors": 3, "n_errored_cases": 4}
    assert saved["case_pass_rate"] == 0.333333  # 2 of 6


def test_the_within_limit_line_counts_task_and_scorer_errors():
    lines = render_run(three_task_errors_and_one_scorer_error(), max_error_rate=0.7).splitlines()
    assert [line for line in lines if "within the" in line] == [
        "_4 of 6 cases (66.7%) had errors; within the 70% limit. See **Errors** below._"]


def test_the_report_gives_the_median_time_then_the_95th_percentile():
    res = Runner(str, ExactMatch()).run(make_ds(10))
    res = dataclasses.replace(res, results=[dataclasses.replace(r, latency_s=float(9 - i))
                                            for i, r in enumerate(res.results)])
    assert re.findall(r"^- \*\*Run:.*, (p50 .*)$", render_run(res), re.M) == ["p50 5.00s, p95 9.00s)"]


def test_failing_cases_stop_at_25_rows_and_say_so():
    for n, more in [(25, []), (27, ["", "_…and 2 more in results.jsonl._"])]:
        lines = render_run(Runner(lambda x: "wrong", ExactMatch()).run(make_ds(n))).splitlines()
        rows = lines[lines.index("|---|---|---|---|---|") + 1:]
        assert len([row for row in rows if row.startswith("| `c")]) == 25 and rows[25:] == more


def test_kinds_of_error_stop_at_25_rows_and_say_so():
    def task(x):
        raise ValueError("x" * (x + 1))  # numbers in a message do not make a new kind of error, and lengths do

    for n, more in [(25, []), (27, ["", "_…and 2 more kinds of error in results.jsonl._"])]:
        lines = render_run(Runner(task, ExactMatch()).run(make_ds(n))).splitlines()
        rows = lines[lines.index("|---:|---|---|---|") + 1:]
        assert len([row for row in rows if row.startswith("| 1 | task |")]) == 25 and rows[25:] == more


def test_judge_dimensions_failing_together_form_one_group():
    def broken(system, prompt, schema):
        raise ConnectionError("connection reset")
    judge = LLMJudge([CORRECTNESS, Dimension_like("tone")], client=broken)
    res = Runner(str, judge).run(make_ds(3))
    (group,) = res.error_groups()
    assert group.source == "correctness, tone, judge" and group.count == 3


def Dimension_like(name):
    from evalkit import Dimension
    return Dimension(name, "x")


def test_reports_lead_with_a_warning_and_group_errors():
    bad = Runner(flaky_task(set(range(8))), ExactMatch(), timeout_s=0.05).run(make_ds())
    report = render_run(bad)
    assert "Don't trust these scores yet.** 8 of 100 cases (8.0%) had errors" in report
    assert "## Errors (8 cases)" in report
    assert "| 8 | task | `TimeoutError: task exceeded 0.05s` |" in report

    ok = Runner(flaky_task({3}), ExactMatch(), timeout_s=0.05).run(make_ds())
    report = render_run(ok)
    # A partly failed judge keeps a real score, so the banner makes no claim about scores.
    assert "_1 of 100 cases (1.0%) had errors; within the 5% limit." in report
    assert "scored 0" not in report
    assert "keeps the average of the samples that worked" in report
    assert "Don't trust" not in report

    cmp = compare_runs(ok, bad)
    text = render_comparison(cmp)
    assert "7 of 7 regression(s) are errors, not worse answers" in text
    assert "| cases with errors | 1 (1.0%) | 8 (8.0%) |" in text


SPEC = '''
import asyncio, os
from evalkit import Eval, Example, Dataset, ExactMatch

ds = Dataset([Example(id=f"c{i:02d}", input=i, expected=str(i)) for i in range(40)])

async def task(x):
    n_bad = int(os.environ.get("N_BAD", "0"))
    if x < n_bad:
        raise TimeoutError("upstream timed out")
    return str(x)

e = Eval(name="e", dataset=ds, task=task, scorers=[ExactMatch()],
         runner_options={"retry_on": ()}, max_error_rate=float(os.environ.get("LIMIT", "0.05")))
'''


@pytest.fixture
def spec(tmp_path, monkeypatch):
    p = tmp_path / "spec.py"
    p.write_text(textwrap.dedent(SPEC))
    monkeypatch.chdir(tmp_path)
    return str(p)


def test_cli_error_rate_limit_and_override(spec, monkeypatch, capsys):
    monkeypatch.setenv("N_BAD", "2")  # 5%: at the limit, passes
    assert main(["run", spec, "-q"]) == 0
    out = capsys.readouterr().out
    assert "2 with errors (5.0%)" in out and "error x2 in task: TimeoutError: upstream timed out" in out

    monkeypatch.setenv("N_BAD", "3")  # 7.5%: fails
    assert main(["run", spec, "-q"]) == 1
    assert "3 of 40 cases (7.5%) had errors, above the 5% limit" in capsys.readouterr().err
    assert main(["run", spec, "-q", "--max-error-rate", "10%"]) == 0
    with pytest.raises(SystemExit) as exc:
        main(["run", spec, "-q", "--max-error-rate", "nope"])
    assert exc.value.code == 2


def test_the_terminal_counts_every_case_of_an_error(spec, monkeypatch, capsys):
    monkeypatch.setenv("N_BAD", "6")  # an error group keeps only its first 5 ids
    assert main(["run", spec, "-q"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("  error ")] == [
        "  error x6 in task: TimeoutError: upstream timed out"]


def test_every_task_failing_is_a_problem_at_any_error_limit():
    def boom(_):
        raise RuntimeError("no key")
    res = Runner(boom, ExactMatch()).run(make_ds(3))
    (problem,) = res.health(max_error_rate=1.0)
    assert "Every task failed: 3 of 3 cases (100.0%) had errors" in problem
    assert "Most common (3 cases, task): RuntimeError: no key" in problem


def test_the_report_never_calls_a_run_where_every_task_failed_within_the_limit():
    def boom(_):
        raise RuntimeError("no key")
    res = Runner(boom, ExactMatch()).run(make_ds(3))
    for report in (render_run(res, max_error_rate=1.0),
                   render_comparison(compare_runs(res, res), max_error_rate=1.0)):
        assert "within the 100% limit" not in report
        assert ("> ⚠ **Don't trust these scores yet.** Every task failed: 3 of 3 cases (100.0%) "
                "had errors, so there are no scores to read.") in report


def test_scorer_errors_on_every_case_are_not_every_task_failing():
    @scorer
    def broken(example, output):
        raise KeyError("label")
    res = Runner(str, [ExactMatch(), broken]).run(make_ds(3))
    assert not res.errors and res.error_rate == 1.0  # every task succeeded; the scorer erred
    assert res.health(max_error_rate=1.0) == []
    (problem,) = res.health()
    assert "Every task failed" not in problem and "above the 5% limit" in problem
    for report in (render_run(res), render_comparison(compare_runs(res, res))):
        assert "Every task failed" not in report
        assert "Don't trust these scores yet.** 3 of 3 cases (100.0%) had errors, above the 5% limit" in report


def test_an_empty_run_is_healthy():
    empty = Runner(str, ExactMatch()).run(Dataset([]))
    assert not empty.every_task_failed  # no tasks ran, so none failed
    assert empty.health(max_error_rate=1.0) == []


def test_cli_fails_when_every_task_failed_even_at_max_error_rate_1(spec, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("N_BAD", "40")
    assert main(["run", spec, "-q", "--max-error-rate", "1"]) == 1
    assert "Every task failed: 40 of 40 cases" in capsys.readouterr().err
    (run_dir,) = (tmp_path / "runs" / "e").iterdir()
    assert "Every task failed" in (run_dir / "report.md").read_text()

    monkeypatch.setenv("N_BAD", "39")
    assert main(["run", spec, "-q", "--max-error-rate", "1"]) == 0


def test_cli_untrustworthy_runs_never_become_the_baseline(spec, monkeypatch, capsys):
    assert main(["run", spec, "-q"]) == 0
    first = capsys.readouterr().out.split("Run ")[1].split(" ")[0]
    monkeypatch.setenv("N_BAD", "10")
    assert main(["run", spec, "-q"]) == 1
    capsys.readouterr()  # the failed run named the first one too
    monkeypatch.setenv("N_BAD", "0")
    assert main(["run", spec, "-q"]) == 0
    assert f"vs {first}" in capsys.readouterr().out


# The spec reads its variables inside the task and the scorer: evalkit loads a spec file once per process.
RAISING_SPEC = '''
import os
from evalkit import Dataset, Eval, Example, scorer

def raise_if(source, x):
    if os.environ["RAISES"] == source and x < int(os.environ["N_BAD"]):
        raise ValueError(f"the {source} raised")

def task(x):
    raise_if("task", x)
    return x

@scorer
def answered(example, output):
    raise_if("scorer", output)
    return True

e = Eval(name="e", dataset=Dataset([Example(id=f"c{i}", input=i) for i in range(10)]), task=task, scorers=[answered])
'''


@pytest.mark.parametrize("source, n_bad, limit, code, baseline", [
    ("scorer", 3, "0.05", 1, "first"),  # above the limit, though no task failed
    ("scorer", 10, "1", 0, "second"),   # every task worked and the errors are within the limit
    ("task", 10, "1", 1, "first"),      # every task failed, which no limit allows
])
def test_the_next_baseline_is_the_last_run_that_can_be_trusted(tmp_path, monkeypatch, capsys,
                                                               source, n_bad, limit, code, baseline):
    (tmp_path / "raising.py").write_text(RAISING_SPEC)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAISES", source)
    codes = []
    for n in (0, n_bad, 0):
        monkeypatch.setenv("N_BAD", str(n))
        codes.append(main(["run", "raising.py", "-q", "--max-error-rate", limit]))
    out = capsys.readouterr().out
    first, second, _ = re.findall(r"^Run (\S+) on ", out, re.M)
    assert re.findall(r"^vs (\S+): ", out, re.M) == [first, {"first": first, "second": second}[baseline]]
    assert codes == [0, code, 0]


NEW_BASELINE = "No previous run to compare against; this run is now the baseline."
NO_BASELINE = "No previous run to compare against. This run had too many errors to become the baseline."


def baseline_lines(out):
    """What each run in the output says about its baseline."""
    return [line for line in out.splitlines() if line.startswith(("No previous run", "vs "))]


@pytest.mark.parametrize("source, n_bad, limit, first_says, second_says", [
    ("scorer", 1, "0.05", NO_BASELINE, NEW_BASELINE),                      # above the limit, though no task failed
    ("task", 10, "1", NO_BASELINE, NEW_BASELINE),                          # every task failed, which no limit allows
    ("scorer", 10, "1", NEW_BASELINE, "vs {}: 10 improved, 0 regressed"),  # above the eval's own limit, not the run's
    ("nobody", 0, "0.05", NEW_BASELINE, "vs {}: 0 improved, 0 regressed"),
])
def test_a_first_run_says_whether_it_is_now_the_baseline(tmp_path, monkeypatch, capsys,
                                                         source, n_bad, limit, first_says, second_says):
    (tmp_path / "raising.py").write_text(RAISING_SPEC)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAISES", source)
    for n in (n_bad, 0):
        monkeypatch.setenv("N_BAD", str(n))
        main(["run", "raising.py", "-q", "--max-error-rate", limit])
    out = capsys.readouterr().out
    first = re.findall(r"^Run (\S+) on ", out, re.M)[0]
    assert baseline_lines(out) == [first_says, second_says.format(first)]


def test_a_first_run_below_a_threshold_is_now_the_baseline(tmp_path, monkeypatch, capsys):
    (tmp_path / "raising.py").write_text(RAISING_SPEC.replace("return True", "return output > 0"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAISES", "nobody")
    assert main(["run", "raising.py", "-q", "--fail-under", "answered=0.95"]) == 1
    captured = capsys.readouterr()
    assert captured.err == "FAIL e: answered: pass rate 90.0% is below the threshold 95.0%\n"
    assert baseline_lines(captured.out) == [NEW_BASELINE]


def limits_shown(text):
    """What a report's warning says about the error limit. The FAIL line names the limit too, in other words."""
    return re.findall(r"had errors[;,] (within|above) the (\S+) limit\. ", text)


def limits_printed(capsys, *command):
    capsys.readouterr()
    assert main([str(arg) for arg in command]) == 0
    return limits_shown(capsys.readouterr().out)


def test_report_and_compare_name_the_limit_saved_with_the_run(tmp_path, monkeypatch, capsys):
    (tmp_path / "raising.py").write_text(RAISING_SPEC)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAISES", "scorer")
    monkeypatch.setenv("N_BAD", "1")
    for limit, code in (("50%", 0), ("0%", 1)):
        assert main(["run", "raising.py", "-q", "--no-baseline", "--max-error-rate", limit]) == code
    loose, strict = sorted((tmp_path / "runs" / "e").iterdir())
    for run, other, shown in ((loose, strict, ("within", "50%")), (strict, loose, ("above", "0%"))):
        assert limits_shown((run / "report.md").read_text(encoding="utf-8")) == [shown]
        assert limits_printed(capsys, "report", run) == [shown]
        assert limits_printed(capsys, "compare", other, run) == [shown]


def test_a_run_saved_without_a_limit_gets_5_percent(tmp_path, capsys):
    ds = Dataset([Example(id="scored", input="a", expected="a"), Example(id="unscored", input="b")])
    run = Runner(str, ExactMatch()).run(ds).save(tmp_path)
    assert "max_error_rate" not in RunResult.load(run).config
    assert limits_printed(capsys, "report", run) == [("above", "5%")]
    assert limits_printed(capsys, "compare", run, run) == [("above", "5%")]


def test_a_task_raising_its_own_timeout_error_keeps_its_message():
    async def task(x):
        raise TimeoutError("upstream API timed out after 30s")
    res = Runner(task, ExactMatch(), timeout_s=5, retry_on=()).run(make_ds(1))
    assert res.results[0].error == "TimeoutError: upstream API timed out after 30s"
