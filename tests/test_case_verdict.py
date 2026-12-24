"""A case passes when the average of its scores meets the case threshold."""
import json

import pytest

from evalkit import (CORRECTNESS, COMPLETENESS, Contains, Dataset, Eval, Example, ExactMatch,
                     LLMJudge, Runner, RunResult, Score, render_comparison, render_run, compare_runs,
                     scorer)

DS = Dataset([Example(id="a", input="q", expected="Paris")])


def answer_with(text):
    return lambda _: text


def test_contains_passes_exact_match_fails_and_the_case_still_passes_by_default():
    res = Runner(answer_with("It's Paris."), [ExactMatch(), Contains()]).run(DS)
    r = res.results[0]
    assert not r.scores["exact_match"].passed and r.scores["contains"].passed
    assert r.case_score == 0.5 and r.passed  # average 0.5 meets the default threshold 0.5
    assert res.case_rule() == "average score ≥ 50%"


def test_a_higher_threshold_or_a_required_scorer_makes_exact_match_a_hard_requirement():
    stricter = Runner(answer_with("It's Paris."), [ExactMatch(), Contains()], case_threshold=0.75).run(DS)
    assert not stricter.results[0].passed
    required = Runner(answer_with("It's Paris."), [ExactMatch(), Contains()],
                      required=["exact_match"]).run(DS)
    assert not required.results[0].passed
    assert required.case_rule() == "average score ≥ 50% and exact_match must pass"
    exact = Runner(answer_with("Paris"), [ExactMatch(), Contains()], required=["exact_match"]).run(DS)
    assert exact.results[0].passed


def test_weights_change_the_average():
    res = Runner(answer_with("It's Paris."), [ExactMatch(), Contains()],
                 weights={"exact_match": 3}, case_threshold=0.3).run(DS)
    assert res.results[0].case_score == pytest.approx(0.25) and not res.results[0].passed
    assert res.case_rule() == "weighted average score ≥ 30%"


def test_judge_overall_is_left_out_of_the_average():
    reply = json.dumps({"correctness": {"reasoning": "", "score": 5},
                        "completeness": {"reasoning": "", "score": 1}})
    judge = LLMJudge([CORRECTNESS, COMPLETENESS], client=lambda *a: reply)
    res = Runner(answer_with("x"), judge).run(DS)
    r = res.results[0]
    assert res.config["weights"] == {"correctness": 1.0, "completeness": 1.0, "judge": 0.0}
    assert r.case_score == 0.5 and r.passed
    assert res.case_rule() == "average score ≥ 50%"  # the overall's weight 0 does not make it weighted


def test_equal_user_weights_are_a_plain_average():
    res = Runner(answer_with("Paris"), [ExactMatch(), Contains()],
                 weights={"exact_match": 2, "contains": 2}).run(DS)
    assert res.case_rule() == "average score ≥ 50%"


def test_task_error_fails_the_case_and_config_is_validated():
    def boom(_):
        raise RuntimeError("down")
    assert not Runner(boom, ExactMatch()).run(DS).results[0].passed
    with pytest.raises(ValueError, match="unknown scores"):
        Runner(str, ExactMatch(), required=["typo"])
    with pytest.raises(ValueError, match="case_threshold"):
        Runner(str, ExactMatch(), case_threshold=2)
    with pytest.raises(ValueError, match="weights"):
        Runner(str, ExactMatch(), weights={"exact_match": 0})


def test_a_task_error_fails_the_case_even_at_case_threshold_0():
    def boom(_):
        raise RuntimeError("down")
    assert Runner(boom, ExactMatch(), case_threshold=0).run(DS).case_pass_rate == 0


def test_case_verdicts_in_summaries_reports_thresholds_and_round_trip(tmp_path):
    ds = Dataset([Example(id=str(i), input=i, expected="Paris") for i in range(4)])
    res = Runner(lambda i: "Paris" if i < 2 else "nope", [ExactMatch(), Contains()]).run(ds)
    assert res.case_pass_rate == 0.5
    assert "cases passed: 2/4 (50.0%); rule: average score ≥ 50%" in res.format_summary()
    assert "- **Cases passed:** 2 of 4 (50.0%), rule: average score ≥ 50%" in render_run(res)
    loaded = RunResult.load(res.save(tmp_path))
    assert [r.passed for r in loaded] == [True, True, False, False]
    assert loaded.results[0].case_score == 1.0

    ev = Eval(name="x", dataset=ds, task=str, scorers=[ExactMatch(), Contains()], thresholds={"case": 0.9})
    assert ev.check_thresholds(res) == ["cases: pass rate 50.0% is below the threshold 90.0%"]

    better = Runner(lambda i: "Paris", [ExactMatch(), Contains()]).run(ds)
    assert "| cases passed (average score ≥ 50%) | 50.0% | 100.0% | +50.0 |" in render_comparison(
        compare_runs(res, better))


def answer_or_crash(x):
    """Echo the input as the answer; raise for None, so a case can have a task error."""
    if x is None:
        raise RuntimeError("down")
    return x


def test_failures_without_a_scorer_are_the_cases_whose_verdict_failed():
    ds = Dataset([Example(id="partial", input="It's Paris.", expected="Paris"),
                  Example(id="wrong", input="Rome", expected="Paris"),
                  Example(id="crash", input=None, expected="Paris")])
    res = Runner(answer_or_crash, [ExactMatch(), Contains()]).run(ds)
    # "partial" fails exact_match but its average (0.5) meets the threshold, so its verdict passes.
    assert [r.example.id for r in res.failures()] == ["wrong", "crash"]
    assert [r.example.id for r in res.failures("exact_match")] == ["partial", "wrong", "crash"]
    required = Runner(answer_or_crash, [ExactMatch(), Contains()], required=["exact_match"]).run(ds)
    assert [r.example.id for r in required.failures()] == ["partial", "wrong", "crash"]
    assert "verdict failed" in RunResult.failures.__doc__


def lenient_scorer(value):
    """A scorer that passes every output but gives it a low value."""
    @scorer(name="lenient", blocking=False)
    def lenient(example, output):
        return Score("lenient", value, passed=True)
    return lenient


def test_still_failing_says_why_each_case_failed():
    ds = Dataset([Example(id="low", input="x"), Example(id="crash", input=None)])
    res = Runner(answer_or_crash, [lenient_scorer(0.4)]).run(ds)
    report = render_comparison(compare_runs(res, res))
    assert "| `low` | average below threshold |" in report
    assert "| `crash` | task error |" in report


def test_a_scorer_that_fails_every_case_is_flagged_as_a_possible_bug():
    ds = Dataset([Example(id=str(i), input=f"It's Paris {i}.", expected="Paris") for i in range(3)]
                 + [Example(id="crash", input=None, expected="Paris")])
    res = Runner(answer_or_crash, [ExactMatch(), Contains()]).run(ds)
    # The crashed case fails every scorer, but says nothing about the scorers, so it is not counted.
    warning = "exact_match failed all 3 cases whose task ran: possible scorer bug"
    assert warning in render_run(res)
    assert warning in render_comparison(compare_runs(res, res))
    assert "contains failed all" not in render_run(res)

    every_task_failed = Runner(answer_or_crash, [ExactMatch()]).run(ds[3:])
    assert "possible scorer bug" not in render_run(every_task_failed)


def test_a_scorer_that_fails_only_some_cases_is_not_flagged():
    ds = Dataset([Example(id="exact", input="Paris", expected="Paris"),
                  Example(id="partial", input="It's Paris.", expected="Paris")])
    res = Runner(answer_or_crash, [ExactMatch(), Contains()]).run(ds)
    assert not res.results[1].scores["exact_match"].passed  # fails one case of two
    assert "possible scorer bug" not in render_run(res)
    assert "possible scorer bug" not in render_comparison(compare_runs(res, res))


def test_the_comparison_warns_about_the_candidates_scorers_only():
    ds = Dataset([Example(id=str(i), input=i, expected="Paris") for i in range(2)])
    always_fails = Runner(lambda i: "It's Paris.", [ExactMatch(), Contains()]).run(ds)
    fails_some = Runner(lambda i: "Paris" if i == 0 else "It's Paris.", [ExactMatch(), Contains()]).run(ds)
    assert "possible scorer bug" not in render_comparison(compare_runs(always_fails, fails_some))
    assert "exact_match failed all 2 cases whose task ran: possible scorer bug" in render_comparison(
        compare_runs(fails_some, always_fails))


def test_the_possible_scorer_bug_warning_does_not_change_the_exit_code(tmp_path, capsys):
    from evalkit.cli import main
    spec = tmp_path / "spec.py"
    spec.write_text(
        "from evalkit import Contains, Dataset, Eval, Example, ExactMatch\n"
        "ds = Dataset([Example(id=str(i), input=i, expected=str(i)) for i in range(3)])\n"
        "e = Eval(name='w', dataset=ds, task=lambda i: f'answer {i}', scorers=[ExactMatch(), Contains()])\n")
    assert main(["run", str(spec), "-o", str(tmp_path / "runs"), "-q"]) == 0
    capsys.readouterr()
    (run_dir,) = (tmp_path / "runs" / "w").iterdir()
    assert "exact_match failed all 3 cases whose task ran" in (run_dir / "report.md").read_text()
