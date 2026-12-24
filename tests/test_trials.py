import asyncio
import io
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

from evalkit import (Contains, Dataset, Eval, ExactMatch, Example, FatalTaskError, Runner, RunResult,
                     Score, SpecError, compare_runs, render_comparison, render_run, scorer)
from evalkit.cli import main
from evalkit.report import _passing_case_failures
from evalkit.trials import change_direction, pass_at_k, pass_hat_k

BOTH = pytest.mark.parametrize("estimator", [pass_at_k, pass_hat_k])


@pytest.mark.parametrize("trials, passes, k, at_k, hat_k", [
    (5, 3, 1, 3 / 5, 3 / 5),
    (5, 3, 2, 9 / 10, 3 / 10),
    (5, 3, 3, 1, 1 / 10),
    (4, 2, 2, 5 / 6, 1 / 6),
    (5, 0, 2, 0, 0),
    (5, 5, 2, 1, 1),
    (5, 4, 5, 1, 0),
    (5, 5, 5, 1, 1),
    (1, 1, 1, 1, 1),
    (1, 0, 1, 0, 0),
])
def test_estimators_match_hand_computed_values(trials, passes, k, at_k, hat_k):
    assert pass_at_k(passes, trials, k) == pytest.approx(at_k)
    assert pass_hat_k(passes, trials, k) == pytest.approx(hat_k)


@pytest.mark.parametrize("trials", [1, 3, 5, 10])
def test_pass_hat_k_is_exactly_one_when_every_trial_passed(trials):
    # A threshold of 1.0 must hold with no float tolerance.
    assert pass_hat_k(trials, trials, trials) == 1.0


@BOTH
@pytest.mark.parametrize("k", [-1, 0, 6])
def test_k_outside_one_to_trials_raises(estimator, k):
    with pytest.raises(ValueError) as exc:
        estimator(3, 5, k)
    assert str(exc.value) == f"k must be between 1 and the number of trials (5), got {k}"


@BOTH
@pytest.mark.parametrize("passes", [-1, 6])
def test_pass_count_outside_zero_to_trials_raises(estimator, passes):
    with pytest.raises(ValueError) as exc:
        estimator(passes, 5, 2)
    assert str(exc.value) == f"passes must be between 0 and the number of trials (5), got {passes}"


# ---- one trial per case reads the same as before trials ------------------

BEFORE = Path(__file__).parent / "fixtures" / "before_trials"
OLD_RUNS = sorted((BEFORE / "saved").iterdir())


def saved_text(name):
    return (BEFORE / name).read_text(encoding="utf-8")


def test_a_run_saved_before_trials_gives_the_same_texts():
    old, new = (RunResult.load(p) for p in OLD_RUNS)
    assert new.format_summary() == saved_text("summary.txt")
    assert render_run(new) == saved_text("report.md")
    assert render_comparison(compare_runs(old, new)) == saved_text("comparison.md")


def without_run_line(text):
    """The text without the lines that hold a run id and times."""
    return [line for line in text.splitlines() if not re.match(r"- \*\*Run:|Run \d", line)]


def test_a_new_run_with_one_trial_gives_the_same_texts(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WRONG", "regresses")
    assert main(["run", str(BEFORE / "spec.py"), "--tag", "smoke", "--max-error-rate", "1",
                 "--no-baseline", "-q", "-o", str(tmp_path)]) == 0
    out = capsys.readouterr().out.splitlines()
    (run_dir,) = (tmp_path / "words").iterdir()
    assert re.fullmatch(r"Run \S+ on 'words' \(5 examples, \d+\.\ds, "
                        r"2 with errors \(40\.0%\), 1 task errors\)", out[1])
    assert [out[0], *out[2:]] == [
        "Selection: tagged smoke (5 cases)",
        *without_run_line(saved_text("summary.txt")),
        "  error x1 in short: scorer error: KeyError: 'length'",
        "  error x1 in task: RuntimeError: upstream closed the connection",
        f"Report: {run_dir / 'report.md'}",
        "",
    ]
    assert without_run_line(render_run(RunResult.load(run_dir))) == without_run_line(saved_text("report.md"))


def test_a_run_saved_before_trials_is_still_the_automatic_baseline(tmp_path, monkeypatch, capsys):
    old = OLD_RUNS[0]
    shutil.copytree(old, tmp_path / "words" / old.name)
    monkeypatch.setenv("WRONG", "regresses")
    assert main(["run", str(BEFORE / "spec.py"), "--tag", "smoke", "--max-error-rate", "1", "-q",
                 "-o", str(tmp_path)]) == 0
    assert f"vs {old.name}: 1 improved, 1 regressed" in capsys.readouterr().out


def test_a_run_saved_without_an_error_limit_is_still_the_automatic_baseline(tmp_path, monkeypatch, capsys):
    old = tmp_path / "words" / OLD_RUNS[0].name
    shutil.copytree(OLD_RUNS[0], old)
    meta = json.loads((old / "run.json").read_text())
    del meta["config"]["max_error_rate"], meta["error_rate"]  # the first version of evalkit saved neither
    (old / "run.json").write_text(json.dumps(meta))
    monkeypatch.setenv("WRONG", "regresses")
    # Not the exit code: 2 of the 5 cases error, which is above the default limit.
    main(["run", str(BEFORE / "spec.py"), "--tag", "smoke", "-q", "-o", str(tmp_path)])
    assert f"vs {old.name}: 1 improved, 1 regressed" in capsys.readouterr().out


# ---- running each case N times -------------------------------------------

CALLS = []  # the input of every task call, also from spec files, which import play() from here


@pytest.fixture(autouse=True)
def no_calls_yet():
    CALLS.clear()


def play(plan):
    """A task that follows a script: plan {"c1": "PFE"} makes c1 pass its first call, fail its second
    and raise on its third. X raises FatalTaskError. The script starts over when it runs out."""
    seen = Counter()

    async def task(x):
        CALLS.append(x)
        step = plan[x][seen[x] % len(plan[x])]
        seen[x] += 1
        await asyncio.sleep(0)
        if step in "EX":
            raise {"E": RuntimeError, "X": FatalTaskError}[step]("script says stop")
        return "right" if step == "P" else "wrong"
    return task


def cases(*ids, tags=()):
    return Dataset([Example(id=i, input=i, expected="right", tags=tags) for i in ids], name="scripted")


def run_plan(plan, scorers=None, **options):
    options.setdefault("trials", max(len(steps) for steps in plan.values()))
    return Runner(play(plan), scorers or [ExactMatch()], **options).run(cases(*plan))


def write_spec(tmp_path, *evals):
    """A spec file with one Eval per text; each text is the Eval's arguments after its name."""
    lines = ["from evalkit import Contains, Eval, ExactMatch", "from test_trials import cases, play"]
    lines += [f"e{i} = Eval(name='e{i}', {args})" for i, args in enumerate(evals)]
    path = tmp_path / "spec.py"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def scripted(plan, scorers="[ExactMatch()]", **more):
    """The Eval arguments for write_spec that run ``plan``."""
    args = {"dataset": f"cases(*{list(plan)})", "task": f"play({plan})", "scorers": scorers,
            **{k: repr(v) for k, v in more.items()}}
    return ", ".join(f"{k}={v}" for k, v in args.items())


def run_cli(tmp_path, spec, *flags):
    return main(["run", spec, "-o", str(tmp_path / "out"), "--no-baseline", "-q", *flags])


def saved_run(tmp_path, name="e0"):
    (run_dir,) = (tmp_path / "out" / name).iterdir()
    return RunResult.load(run_dir)


def test_each_trial_is_a_result_in_dataset_order_then_trial_order():
    async def slow_first_case(x):
        await asyncio.sleep(0.01 if x == "c0" else 0)
        return "right"

    seen = []
    res = Runner(slow_first_case, ExactMatch(), trials=3, on_result=seen.append).run(cases("c0", "c1"))
    assert [(r.example.id, r.trial) for r in res] == [
        ("c0", 1), ("c0", 2), ("c0", 3), ("c1", 1), ("c1", 2), ("c1", 3)]
    assert seen[0].example.id == "c1" and len(seen) == 6  # called as each trial ends


def test_a_case_runs_once_by_default():
    res = Runner(play({"c0": "P"}), ExactMatch()).run(cases("c0"))
    assert [r.trial for r in res] == [1] and CALLS == ["c0"]
    assert res.config["trials"] == 1


def test_every_trial_gets_the_same_example():
    got = []
    ds = cases("c0")
    Runner(lambda ex: got.append(ex) or "right", ExactMatch(), pass_example=True, trials=3).run(ds)
    assert len(got) == 3 and all(ex is ds[0] for ex in got)


def test_retries_stay_inside_one_trial():
    res = run_plan({"c0": "EPP"}, trials=2, retries=1, backoff_s=0)
    assert [(r.trial, r.attempts, r.error) for r in res] == [(1, 2, None), (2, 1, None)]
    assert len(CALLS) == 3


def test_one_concurrency_cap_covers_all_trials_of_all_cases():
    live = peak = 0

    async def task(x):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.005)
        live -= 1
        return "right"

    Runner(task, ExactMatch(), trials=5, concurrency=3).run(cases("c0", "c1"))
    assert peak == 3


def test_a_fatal_error_stops_only_its_own_trial():
    res = run_plan({"c0": "PXPFP"}, retries=3, backoff_s=0)
    assert [r.error for r in res] == [None, "FatalTaskError: script says stop", None, None, None]
    assert [r.scores["exact_match"].value for r in res] == [1, 0, 1, 0, 1]
    assert len(CALLS) == 5


@pytest.mark.parametrize("trials", [0, -1])
def test_a_trial_count_below_one_is_refused(trials):
    with pytest.raises(ValueError, match=f"trials must be >= 1, got {trials}$"):
        Runner(str, ExactMatch(), trials=trials)
    with pytest.raises(SpecError, match=f"Eval 'x': trials must be >= 1, got {trials}$"):
        Eval(name="x", dataset=cases("c0"), task=str, scorers=[ExactMatch()], trials=trials)


def test_trials_in_runner_options_points_to_the_eval_setting():
    with pytest.raises(SpecError, match=r"Eval 'x': .*runner_options.*use Eval\(trials=\.\.\.\)"):
        Eval(name="x", dataset=cases("c0"), task=str, scorers=[ExactMatch()], runner_options={"trials": 1})


@pytest.mark.parametrize("flags, trials", [([], 5), (["--trials", "1"], 1), (["--trials", "3"], 3)])
def test_the_flag_overrides_the_evals_trials(tmp_path, capsys, flags, trials):
    spec = write_spec(tmp_path, scripted({"c0": "P", "c1": "P"}, trials=5))
    assert run_cli(tmp_path, spec, *flags) == 0
    assert Counter(CALLS) == {"c0": trials, "c1": trials}
    assert saved_run(tmp_path).config["trials"] == trials


@pytest.mark.parametrize("flag", ["--trials", "--limit", "--sample"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_a_flag_below_one_exits_2_before_any_task(tmp_path, capsys, flag, value):
    spec = write_spec(tmp_path, scripted({"c0": "P", "c1": "P"}), scripted({"c0": "P"}))
    assert run_cli(tmp_path, spec, flag, value) == 2
    assert capsys.readouterr().err == f"evalkit: error: {flag} must be >= 1, got {value}\n"
    assert CALLS == []


@pytest.mark.parametrize("wrong, message", [
    ({"trials": 0}, "Eval 'e1': trials must be >= 1, got 0"),
    ({"runner_options": {"trials": 2}}, "use Eval(trials=...)"),
])
def test_a_bad_second_eval_stops_the_first_one_too(tmp_path, capsys, wrong, message):
    spec = write_spec(tmp_path, scripted({"c0": "P"}), scripted({"c0": "P"}, **wrong))
    assert run_cli(tmp_path, spec) == 2
    assert message in capsys.readouterr().err
    assert CALLS == []


def test_progress_counts_trials(tmp_path, monkeypatch, capsys):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(sys, "stderr", Terminal())
    spec = write_spec(tmp_path, scripted({"c0": "P", "c1": "P"}, trials=2))
    assert main(["run", spec, "-o", str(tmp_path / "out"), "--no-baseline"]) == 0
    assert re.findall(r"e0: (\S+)", sys.stderr.getvalue()) == ["1/4", "2/4", "3/4", "4/4"]
    sys.stderr.truncate(0)
    assert main(["run", spec, "-o", str(tmp_path / "out"), "--no-baseline", "--trials", "3"]) == 0
    assert sys.stderr.getvalue().count("/6") == 6


def test_saved_runs_keep_the_trial_numbers(tmp_path):
    res = run_plan({"c0": "PFP", "c1": "FFP"})
    out = res.save(tmp_path)
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [(row["id"], row["trial"]) for row in rows] == [
        ("c0", 1), ("c0", 2), ("c0", 3), ("c1", 1), ("c1", 2), ("c1", 3)]
    assert json.loads((out / "run.json").read_text())["config"]["trials"] == 3
    loaded = RunResult.load(out)
    assert [r.trial for r in loaded] == [1, 2, 3, 1, 2, 3]
    assert loaded.summary() == res.summary()


def test_a_run_saved_before_trials_loads_as_one_trial_per_case():
    old = RunResult.load(OLD_RUNS[0])
    assert [r.trial for r in old] == [1] * 5
    assert "trials" not in old.config


# ---- pass@k, pass^k and thresholds ---------------------------------------

# Pass rate 12/20 = 60%, pass@k 3/4 = 75%, pass^k 1/4 = 25%: no number can stand in for another.
SUITE = {"c0": "PPPPP", "c1": "PFPFP", "c2": "FFFFF", "c3": "PPFPP"}


@scorer(blocking=False)
def answered(example, output):
    return output in ("right", "wrong")


@scorer(blocking=False)
def lenient(example, output):
    """Passes every case but c2, where it always fails."""
    return example.id != "c2"


def test_suite_rates_average_over_cases():
    rates = run_plan(SUITE).trial_rates("exact_match")
    assert (rates.pass_at_k, rates.pass_hat_k) == (0.75, 0.25)


def test_the_verdict_and_a_scorer_have_their_own_rates():
    # The verdict is the average of both scorers, so it passes wherever lenient passes.
    res = run_plan(SUITE, [ExactMatch(), lenient])
    assert res.trial_rates() == res.trial_rates("lenient")
    assert (res.trial_rates().pass_at_k, res.trial_rates().pass_hat_k) == (0.75, 0.75)
    assert res.trial_rates("exact_match").pass_hat_k == 0.25


def test_passes_by_case_counts_each_cases_trials():
    res = run_plan(SUITE, [ExactMatch(), lenient])
    assert res.passes_by_case("exact_match") == {"c0": (5, 5), "c1": (3, 5), "c2": (0, 5), "c3": (4, 5)}
    assert res.passes_by_case() == {"c0": (5, 5), "c1": (5, 5), "c2": (0, 5), "c3": (5, 5)}


def test_an_unknown_scorer_has_no_rates():
    with pytest.raises(KeyError, match="Unknown scorer 'nope'"):
        run_plan({"c0": "P"}).trial_rates("nope")


def test_an_empty_run_has_no_rates_to_average():
    empty = Runner(play({}), ExactMatch(), trials=3).run(Dataset([]))
    assert (empty.trial_rates().pass_at_k, empty.trial_rates().pass_hat_k) == (0.0, 0.0)


def test_rates_and_trials_survive_save_and_load(tmp_path):
    res = run_plan({"c0": "PFP", "c1": "FFF", "c2": "PPP"})
    loaded = RunResult.load(res.save(tmp_path))
    assert loaded.trials == 3 and loaded.n_cases == 3
    assert loaded.trial_rates("exact_match") == res.trial_rates("exact_match")
    assert loaded.trial_rates("exact_match").pass_at_k == pytest.approx(2 / 3)


def test_trials_are_counted_from_the_results_not_the_config():
    res = run_plan(SUITE)
    res.config.clear()
    assert (res.trials, res.n_cases, len(res)) == (5, 4, 20)
    old = RunResult.load(OLD_RUNS[0])
    assert (old.trials, old.n_cases) == (1, 5)


THRESHOLDS = [
    ("exact_match", 0.60, "exact_match: pass rate 60.0% is below the threshold 61.0%"),
    ("exact_match:pass_rate", 0.60, "exact_match: pass rate 60.0% is below the threshold 61.0%"),
    ("exact_match:mean", 0.60, "exact_match: mean 60.0% is below the threshold 61.0%"),
    ("exact_match:pass@k", 0.75, "exact_match: pass@k 75.0% is below the threshold 76.0%"),
    ("exact_match:pass^k", 0.25, "exact_match: pass^k 25.0% is below the threshold 26.0%"),
]


@pytest.mark.parametrize("key, rate, problem", THRESHOLDS)
def test_scorer_thresholds_gate_on_both_sides(tmp_path, capsys, key, rate, problem):
    # Every trial passes one of the two scorers, so every verdict passes: 100% can't stand in for these.
    spec = write_spec(tmp_path, scripted(SUITE, "[ExactMatch(), Contains('wrong')]", trials=5))
    assert run_cli(tmp_path, spec, "--fail-under", f"{key}={rate}") == 0
    assert run_cli(tmp_path, spec, "--fail-under", f"{key}={rate + 0.01}") == 1
    assert f"FAIL e0: {problem}\n" in capsys.readouterr().err


@pytest.mark.parametrize("key, rate, problem", [
    ("case", 0.60, "trials: pass rate 60.0% is below the threshold 61.0%"),
    ("case:pass_rate", 0.60, "trials: pass rate 60.0% is below the threshold 61.0%"),
    ("case:pass@k", 0.75, "case: pass@k 75.0% is below the threshold 76.0%"),
    ("case:pass^k", 0.25, "case: pass^k 25.0% is below the threshold 26.0%"),
])
def test_case_thresholds_gate_on_both_sides(tmp_path, capsys, key, rate, problem):
    # answered passes every trial, so only the required exact_match gives the verdict these numbers.
    ev = Eval(name="x", dataset=cases(*SUITE), task=play(SUITE), scorers=[answered, ExactMatch()], trials=5,
              runner_options={"required": ["exact_match"]}, thresholds={key: rate})
    res = ev.runner().run(ev.load_dataset())
    assert ev.check_thresholds(res) == []
    assert ev.check_thresholds(res, {key: rate + 0.01}) == [problem]
    assert ev.check_thresholds(res, {"answered:pass^k": 1.0, "answered:pass@k": 1.0}) == []


@pytest.mark.parametrize("steps, code", [("PPPPP", 0), ("PPPPF", 1)])
def test_pass_hat_k_of_one_fails_on_a_single_failed_trial(tmp_path, capsys, steps, code):
    plan = {"c0": "PPPPP", "c1": steps, "c2": "PPPPP"}
    by_eval = write_spec(tmp_path, scripted(plan, trials=5, thresholds={"exact_match:pass^k": 1.0}))
    assert run_cli(tmp_path, by_eval) == code
    (tmp_path / "flag").mkdir()
    by_flag = write_spec(tmp_path / "flag", scripted(plan, trials=5))
    assert run_cli(tmp_path, by_flag, "--fail-under", "exact_match:pass^k=1.0") == code


SCORER_STATS = "use :pass_rate, :mean, :pass@k or :pass^k"
CASE_STATS = "use :pass_rate, :pass@k or :pass^k"
UNKNOWN_KEYS = [
    ("exact_match:pass@3", f"unknown statistic 'pass@3' in the threshold 'exact_match:pass@3'; {SCORER_STATS}"),
    ("exact_match:median", f"unknown statistic 'median' in the threshold 'exact_match:median'; {SCORER_STATS}"),
    ("case:mean", f"unknown statistic 'mean' in the threshold 'case:mean'; {CASE_STATS}"),
    ("case:pass^5", f"unknown statistic 'pass^5' in the threshold 'case:pass^5'; {CASE_STATS}"),
    ("nope", "thresholds for unknown scorers ['nope'] (have ['exact_match'])"),
    ("nope:pass^k", "thresholds for unknown scorers ['nope'] (have ['exact_match'])"),
]


@pytest.mark.parametrize("key, message", UNKNOWN_KEYS)
def test_an_unknown_threshold_exits_2_before_any_task(tmp_path, capsys, key, message):
    in_second_eval = write_spec(tmp_path, scripted({"c0": "P"}), scripted({"c0": "P"}, thresholds={key: 0.5}))
    assert run_cli(tmp_path, in_second_eval) == 2
    assert capsys.readouterr().err == f"evalkit: error: Eval 'e1': {message}\n"
    assert CALLS == []


@pytest.mark.parametrize("minimum, shown", [
    ("90", "90"), ("1.01", "1.01"), ("-0.1", "-0.1"), ("float('nan')", "nan"), ("'90%'", "'90%'")])
def test_a_threshold_outside_0_to_1_exits_2_before_any_task(tmp_path, capsys, minimum, shown):
    one = f"{scripted({'c0': 'P'})}, thresholds={{'case': 1, 'exact_match': 0}}"  # the ends of the range are allowed
    two = f"{scripted({'c0': 'P'})}, thresholds={{'case': 1, 'exact_match:mean': {minimum}}}"
    assert run_cli(tmp_path, write_spec(tmp_path, one, two)) == 2
    assert capsys.readouterr().err == (
        f"evalkit: error: Eval 'e1': threshold 'exact_match:mean' must be in [0, 1], got {shown}\n")
    assert CALLS == []


@pytest.mark.parametrize("key, message", UNKNOWN_KEYS)
def test_an_unknown_fail_under_exits_2_before_any_task(tmp_path, capsys, key, message):
    # The first eval has a scorer called nope, so only the second one refuses that name.
    first = scripted({"c0": "P"}, "[ExactMatch(), Contains(name='nope')]" if "nope" in key else "[ExactMatch()]")
    spec = write_spec(tmp_path, first, scripted({"c0": "P"}))
    assert run_cli(tmp_path, spec, "--fail-under", f"{key}=0.5") == 2
    refused = "e1" if "nope" in key else "e0"
    assert capsys.readouterr().err == f"evalkit: error: Eval '{refused}': {message}\n"
    assert CALLS == []


def test_check_thresholds_refuses_unknown_extra_keys():
    ev = Eval(name="x", dataset=cases("c0"), task=str, scorers=[ExactMatch()])
    with pytest.raises(SpecError, match="unknown statistic 'pass@3'"):
        ev.check_thresholds(run_plan({"c0": "P"}), {"exact_match:pass@3": 0.5})


def test_a_threshold_for_a_score_the_result_lacks_is_reported():
    ev = Eval(name="x", dataset=cases("c0"), task=str, scorers=[ExactMatch(), answered], thresholds={"answered": 1})
    assert ev.check_thresholds(run_plan({"c0": "P"})) == ["answered: no such scorer (have ['exact_match'])"]


# ---- summary, report and error alarm -------------------------------------

def lines_with(text, start):
    return [line for line in text.splitlines() if line.startswith(start)]


def section(text, title):
    """The lines of one report section, without blank lines."""
    assert f"\n## {title}\n" in text
    body = text.split(f"\n## {title}\n")[1].split("\n## ")[0]
    return [line for line in body.splitlines() if line]


def test_the_summary_shows_the_rates_over_trials():
    res = run_plan(SUITE, [answered, ExactMatch()], required=["exact_match"])
    lines = res.format_summary().splitlines()
    assert re.fullmatch(r"Run \S+ on 'scripted' \(4 cases, 5 trials each, \d+\.\ds, "
                        r"0 trials with errors \(0\.0%\), 0 task errors\)", lines[0])
    assert lines[1:] == [
        "scorer       |   mean |   pass | pass@k | pass^k |    passed | errors",
        "-" * 68,
        "answered     | 100.0% | 100.0% | 100.0% | 100.0% |   20/20   | 0",
        "exact_match  |  60.0% |  60.0% |  75.0% |  25.0% |   12/20   | 0",
        "case verdict |        |  60.0% |  75.0% |  25.0% |   12/20   |",
        "trials passed: 12/20 (60.0%); rule: average score ≥ 50% and exact_match must pass",
        "trials failed: c2 5/5, c1 2/5, c3 1/5",
    ]


def test_the_summary_names_at_most_ten_cases_that_failed_a_trial():
    plan = {f"c{i:02d}": "PF" for i in range(11)}
    ten = ", ".join(f"c{i:02d} 1/2" for i in range(10))
    assert run_plan(plan).format_summary().splitlines()[-1] == f"trials failed: {ten} and 1 more"
    del plan["c10"]
    assert run_plan(plan).format_summary().splitlines()[-1] == f"trials failed: {ten}"


def test_the_summary_names_no_cases_when_every_trial_passed():
    assert "failed" not in run_plan({"c0": "PP"}).format_summary()


def test_the_report_shows_the_rates_over_trials():
    text = render_run(run_plan(SUITE, [answered, ExactMatch()], required=["exact_match"]))
    assert lines_with(text, "- **Dataset:**")[0].startswith(
        "- **Dataset:** scripted, 4 cases, 5 trials each (20 trials), fingerprint `")
    assert lines_with(text, "- **Trials passed:**") == [
        "- **Trials passed:** 12 of 20 (60.0%), rule: average score ≥ 50% and exact_match must pass"]
    assert lines_with(text, "- **Errors:**") == ["- **Errors:** 0 trials (0.0%); 0 in the task, 0 in scorers"]
    assert "Cases passed" not in text
    assert section(text, "Scores") == [
        "| scorer | pass rate | pass@k | pass^k | mean | passed | scorer errors |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| answered | 100.0% | 100.0% | 100.0% | 100.0% | 20/20 | 0 |",
        "| exact_match | 60.0% | 75.0% | 25.0% | 60.0% | 12/20 | 0 |",
        "| case verdict | 60.0% | 75.0% | 25.0% | | 12/20 | |",
        "_k = 5, the trials per case. pass@k is the share of cases that passed at least one trial, "
        "pass^k the share that passed every trial._",
    ]


def test_the_reports_verdict_row_has_the_verdicts_own_rates():
    # Each scorer passes 6 trials of 20 and the verdict passes 12, so neither can stand in for it.
    text = render_run(graded(plan_of(["AAAAA", "BBBBB", "ABFFF", "FFFFF"]), A, B))
    assert section(text, "Scores")[2:5] == [
        "| a | 30.0% | 50.0% | 25.0% | 30.0% | 6/20 | 0 |",
        "| b | 30.0% | 50.0% | 25.0% | 30.0% | 6/20 | 0 |",
        "| case verdict | 60.0% | 75.0% | 50.0% | | 12/20 | |"]


def test_the_report_counts_the_trials_each_case_passed():
    text = render_run(run_plan(SUITE, [ExactMatch(), lenient]))
    assert section(text, "Trials passed per case") == [
        "| id | case verdict | exact_match | lenient |",
        "|---|---:|---:|---:|",
        "| `c2` | 0/5 | 0/5 | 0/5 |",
        "| `c0` | 5/5 | 5/5 | 5/5 |",
        "| `c1` | 5/5 | 3/5 | 5/5 |",
        "| `c3` | 5/5 | 4/5 | 5/5 |",
    ]


def test_the_per_case_table_stops_at_25_rows_and_says_so():
    plan = {f"c{i:02d}": "PP" for i in range(26)} | {"c25": "PF"}
    rows = section(render_run(run_plan(plan)), "Trials passed per case")
    assert rows[2] == "| `c25` | 1/2 | 1/2 |"
    assert [r.split("`")[1] for r in rows[3:-1]] == [f"c{i:02d}" for i in range(24)]
    assert rows[-1] == "_…and 1 more in results.jsonl._"
    del plan["c24"]
    rows = section(render_run(run_plan(plan)), "Trials passed per case")
    assert len(rows) == 27 and "more" not in rows[-1]


def test_failing_rows_show_the_trial():
    text = render_run(run_plan(SUITE))
    title = "Failing `exact_match` (8 trials)"
    assert section(text, title)[:4] == [
        "| id | trial | input | expected | output | reason |",
        "|---|---:|---|---|---|---|",
        "| `c1` | 2 | `c1` | `right` | `wrong` | `expected 'right', got 'wrong'` |",
        "| `c1` | 4 | `c1` | `right` | `wrong` | `expected 'right', got 'wrong'` |",
    ]
    assert "| `c3` | 3 |" in text


def test_two_trials_per_case_already_read_as_trials():
    text = render_run(run_plan({"c0": "PF"}))
    assert "- **Dataset:** scripted, 1 cases, 2 trials each (2 trials), fingerprint" in text
    assert section(text, "Failing `exact_match` (1 trials)")[2].startswith("| `c0` | 2 | `c0` |")


def test_the_tag_table_counts_trials():
    res = Runner(play({"c0": "PF", "c1": "PP"}), ExactMatch(), trials=2).run(cases("c0", "c1", tags=["core"]))
    assert res.by_tag()["core"]["exact_match"].n_passed == 3
    assert section(render_run(res), "By tag") == [
        "| tag | trials | exact_match |", "|---|---:|---:|", "| core | 4 | 75.0% |"]


def test_the_always_failing_scorer_warning_counts_trials():
    text = render_run(run_plan({"c0": "FE", "c1": "FF"}))
    assert "exact_match failed all 3 trials whose task ran: possible scorer bug" in text


def test_a_scorer_that_fails_passing_trials_is_counted_in_trials():
    res = run_plan({"c0": "PF", "c1": "FP"}, [ExactMatch(), answered])
    assert _passing_case_failures(res) == ["- exact_match: fails 2 trials that pass overall"]
    res = run_plan({"c0": "PF"}, [ExactMatch(), answered])
    assert _passing_case_failures(res) == ["- exact_match: fails 1 trial that passes overall"]


def test_the_error_alarm_counts_trials(tmp_path, capsys):
    # One errored trial is 5% of the 20 trials, though it touches 25% of the cases.
    one = {"c0": "PPEPP", "c1": "PPPPP", "c2": "PPPPP", "c3": "PPPPP"}
    res = run_plan(one)
    assert res.error_rate == 0.05 and res.health() == []
    assert "_1 of 20 trials (5.0%) had errors; within the 5% limit. See **Errors** below._" in render_run(res)

    two = {**one, "c1": "EPPPP"}
    message = "2 of 20 trials (10.0%) had errors, above the 5% limit"
    (problem,) = run_plan(two).health()
    assert problem == (f"{message}, so the scores are not trustworthy. "
                       "Most common (2 trials, task): RuntimeError: script says stop")
    assert f"{message}. So many errors" in render_run(run_plan(two))
    (tmp_path / "one").mkdir()
    assert run_cli(tmp_path, write_spec(tmp_path / "one", scripted(one, trials=5))) == 0
    assert run_cli(tmp_path, write_spec(tmp_path, scripted(two, trials=5))) == 1
    assert message in capsys.readouterr().err


def test_every_task_failing_counts_trials():
    res = run_plan({"c0": "EE", "c1": "EE"})
    (problem,) = res.health()
    assert problem.startswith("Every task failed: 4 of 4 trials (100.0%) had errors")
    assert "Every task failed: 4 of 4 trials (100.0%) had errors" in render_run(res)


def test_an_error_group_lists_each_case_once():
    (group,) = run_plan({"c0": "EEEEEE", "c1": "PPPPPE"}).error_groups()
    assert (group.count, group.example_ids, group.more_ids) == (7, ("c0", "c1"), False)
    text = render_run(run_plan({"c0": "EEEEEE", "c1": "PPPPPE"}))
    assert section(text, "Errors (7 trials)")[1:] == [
        "| trials | where | error | example ids |", "|---:|---|---|---|",
        "| 7 | task | `RuntimeError: script says stop` | `c0, c1` |"]
    assert "A task error zeroes every score for its trial and" in text


@pytest.mark.parametrize("n, ids", [(5, "c0, c1, c2, c3, c4"), (6, "c0, c1, c2, c3, c4 …")])
def test_an_error_group_marks_the_ids_it_leaves_out(n, ids):
    for steps in ("E", "EE"):
        assert f"| `{ids}` |" in render_run(run_plan({f"c{i}": steps for i in range(n)}))


# ---- the noise margin ----------------------------------------------------

@pytest.mark.parametrize("before, after, direction", [
    ((5, 5), (3, 5), 0), ((5, 5), (2, 5), -1),          # sqrt(5) = 2.2, so 3 trials
    ((10, 10), (7, 10), 0), ((10, 10), (6, 10), -1),    # sqrt(10) = 3.2, so 4
    ((8, 9), (6, 9), 0), ((8, 9), (5, 9), -1),          # exactly sqrt(9), which floats get wrong
    ((20, 20), (16, 20), 0), ((20, 20), (15, 20), -1),  # sqrt(20) = 4.5, so 5
    ((1, 1), (0, 1), -1),
    ((8, 9), (10, 18), -1), ((8, 9), (11, 18), 0),      # different N: the smaller one sets the margin
    ((5, 5), (7, 10), 0), ((20, 20), (28, 40), -1), ((20, 20), (32, 40), 0),
])
def test_a_change_counts_from_the_square_root_of_the_trials(before, after, direction):
    assert change_direction(*before, *after) == direction
    assert change_direction(*after, *before) == -direction


@pytest.mark.parametrize("before, after, direction", [
    ((5, 5), (4, 5), -1), ((4, 5), (5, 5), 1), ((4, 5), (4, 5), 0),
    ((5, 5), (9, 10), -1), ((9, 10), (5, 5), 1), ((5, 5), (10, 10), 0),
])
def test_without_a_margin_any_change_in_the_rate_counts(before, after, direction):
    assert change_direction(*before, *after, margin=False) == direction


@pytest.mark.parametrize("before, after", [((5, 5), (5, 5)), ((5, 5), (10, 10)), ((0, 0), (0, 0))])
def test_an_equal_rate_is_no_change(before, after):
    assert change_direction(*before, *after) == 0


# ---- comparing pass counts -----------------------------------------------

def steps(passes, trials=5, errors=0):
    """The script of one case: its passes, then its errored trials, then plain failures."""
    return "P" * passes + "E" * errors + "F" * (trials - passes - errors)


def grade(name="grounded", passing="P"):
    """A scorer that passes the steps in ``passing``. On S it crashes; on J it passes with an error, as a
    judge does when some of its samples failed."""
    @scorer(name=name, blocking=False)
    def check(example, output):
        if output == "S":
            raise ValueError("script says crash")
        return Score(name, 1.0, error="1 of 3 judge samples failed") if output == "J" else output in passing
    return check


def play_steps(plan):
    """A task that returns the steps themselves, so each scorer can judge them its own way. E raises."""
    seen = Counter()

    async def task(x):
        step = plan[x][seen[x]]
        seen[x] += 1
        if step == "E":
            raise RuntimeError("script says stop")
        return step
    return task


def graded(plan, *scorers, thresholds=None):
    res = Runner(play_steps(plan), scorers or [grade()], trials=max(map(len, plan.values()))).run(cases(*plan))
    if thresholds is not None:
        res.config["thresholds"] = thresholds
    return res


def plan_of(scripts):
    """A list of scripts stands for cases c0, c1 and so on."""
    return {f"c{i}": s for i, s in enumerate(scripts)} if isinstance(scripts, list) else scripts


def compared(before, after, *scorers, thresholds=None):
    return compare_runs(graded(plan_of(before), *scorers), graded(plan_of(after), *scorers, thresholds=thresholds))


def moves(changes):
    """Each count change as text: its case, scorer and counts, and whether it is labelled errored."""
    return [f"{c.case or 'total'} {c.scorer} {c.counts}{' errored' * c.errored}" for c in changes]


def counted(cmp):
    """What a comparison counts: the cases that regressed and improved, then the totals that fell and rose."""
    return ([c.id for c in cmp.regressions], [c.id for c in cmp.improvements],
            moves(cmp.suite_drops), moves(cmp.suite_gains))


NOTHING = ([], [], [], [])
ALWAYS = {"grounded": 1.0}


@pytest.mark.parametrize("n, noise, change", [(5, 2, 3), (9, 2, 3), (10, 3, 4), (20, 4, 5)])
def test_a_case_moves_only_from_the_margin(n, noise, change):
    full, small, large = steps(n, n), steps(n - noise, n), steps(n - change, n)
    assert counted(compared([full], [small])) == NOTHING
    assert counted(compared([small], [full])) == NOTHING
    # One case is also the whole suite, and a total whose case counted is not reported again.
    assert counted(compared([full], [large])) == (["c0"], [], [], [])
    assert counted(compared([large], [full])) == ([], ["c0"], [], [])


def test_a_case_regresses_when_any_shared_scorer_does():
    a, b, c = grade("a", "PA"), grade("b", "PB"), grade("c", "PAB")
    cmp = compared(["PPPPP"], ["PAAAF"], a, b, c)  # a 4/5, b 1/5, c 4/5
    (change,) = cmp.regressions
    assert change.scorers == ("b",) and moves(change.counts) == ["c0 b 5/5 to 1/5"]
    assert moves(cmp.within_noise) == ["c0 a 5/5 to 4/5", "c0 c 5/5 to 4/5"]
    assert {n: (d.n_regressed, d.n_improved) for n, d in cmp.scorers.items()} == {
        "a": (0, 0), "b": (1, 0), "c": (0, 0)}


def test_an_improved_case_names_only_the_scorers_that_counted():
    cmp = compared(["FFFFF"], ["AAAAB"], grade("a", "PA"), grade("b", "PB"))  # a 4/5, b 1/5
    (change,) = cmp.improvements
    assert change.scorers == ("a",) and moves(change.counts) == ["c0 a 0/5 to 4/5"]


def test_a_case_can_regress_on_one_scorer_and_improve_on_another():
    cmp = compared(["AAAAA"], ["BBBBB"], grade("a", "A"), grade("b", "B"))
    assert counted(cmp) == (["c0"], ["c0"], [], [])
    assert (cmp.regressions[0].scorers, cmp.improvements[0].scorers) == (("a",), ("b",))


def test_a_moved_case_shows_a_trial_that_passed_and_one_that_failed():
    cmp = compared(["FPPPP"], ["PFFFF"])
    (change,) = cmp.regressions
    assert (change.baseline.trial, change.candidate.trial) == (2, 2)
    (change,) = compared(["PFFFF"], ["FPPPP"]).improvements
    assert (change.baseline.trial, change.candidate.trial) == (2, 2)


def test_a_shown_trial_needs_only_one_of_the_scorers():
    (change,) = compared(["APPPP"], ["BFFFF"], grade("a", "PA"), grade("b", "PB")).regressions
    assert change.scorers == ("a", "b")
    assert (change.baseline.trial, change.candidate.trial) == (1, 1)


def test_a_shown_trial_can_come_from_any_of_the_scorers():
    # The first candidate trial passes a and fails b.
    (change,) = compared(["PPPPP"], ["AFFFF"], grade("a", "PA"), grade("b", "PB")).regressions
    assert change.scorers == ("a", "b") and change.candidate.trial == 1


FULL, LESS_1, LESS_2, LESS_3 = steps(5), steps(4), steps(3), steps(2)


@pytest.mark.parametrize("after, total", [
    ([LESS_2] * 4, "12/20"),
    ([LESS_2, LESS_1, LESS_1, LESS_1], "15/20"),
    ([LESS_1] * 4, None),
    ([LESS_2, LESS_2, FULL, FULL], None),
])
def test_the_suite_check_finds_a_small_drop_in_every_case(after, total):
    drop = [f"total grounded 20/20 to {total}"] if total else []
    gain = [f"total grounded {total} to 20/20"] if total else []
    assert counted(compared([FULL] * 4, after)) == ([], [], drop, [])
    assert counted(compared(after, [FULL] * 4)) == ([], [], [], gain)


def test_the_suite_check_leaves_out_a_scorer_with_a_case_that_counted_that_way():
    assert counted(compared([FULL] * 4, [LESS_3] + [LESS_2] * 3)) == (["c0"], [], [], [])
    assert counted(compared([LESS_3] + [LESS_2] * 3, [FULL] * 4)) == ([], ["c0"], [], [])


def test_the_suite_check_reports_both_directions_of_one_scorer():
    # c0 improves by itself, and the total still falls.
    before, after = [LESS_3] + [FULL] * 5, [FULL] + [LESS_2] * 5
    assert counted(compared(before, after)) == ([], ["c0"], ["total grounded 27/30 to 20/30"], [])
    assert counted(compared(after, before)) == (["c0"], [], [], ["total grounded 20/30 to 27/30"])


def test_the_suite_check_of_one_scorer_ignores_cases_that_counted_for_another():
    a, b = grade("a", "PA"), grade("b", "PB")
    # Scorer a loses 3 trials of c0. Scorer b loses 2 of each case.
    before, after = ["PPPPP"] * 4, ["PPBFF"] + ["PPPAA"] * 3
    after[0] = "PPBFF"  # a 2/5, b 3/5
    assert counted(compared(before, after, a, b)) == (["c0"], [], ["total b 20/20 to 12/20"], [])
    assert counted(compared(after, before, a, b)) == ([], ["c0"], [], ["total b 12/20 to 20/20"])


def test_totals_cover_only_the_shared_cases():
    before = {"old": FULL, **{f"c{i}": FULL for i in range(4)}}
    after = {**{f"c{i}": LESS_2 for i in range(4)}, "new": FULL}
    cmp = compared(before, after)
    assert counted(cmp) == ([], [], ["total grounded 20/20 to 12/20"], [])
    assert (cmp.only_in_baseline, cmp.only_in_candidate, cmp.n_shared) == (["old"], ["new"], 4)
    # The lost case would be a drop, and the added one a gain, if either counted.
    assert counted(compared({"c0": FULL, "c1": FULL}, {"c0": FULL, "c2": steps(0)})) == NOTHING
    assert counted(compared({"c0": FULL}, {"c1": steps(0)})) == NOTHING


ERRORED = [  # (before, after, how the move is labelled); each also holds the other way round
    (steps(5), steps(2, errors=2), "c0 grounded 5/5 to 2/5 errored"),
    (steps(5), steps(2, errors=1), "c0 grounded 5/5 to 2/5 errored"),  # with that trial it loses 2
    (steps(5), steps(2, errors=3), "c0 grounded 5/5 to 2/5 errored"),
    (steps(5), steps(3, errors=1), "c0 grounded 5/5 to 3/5"),          # too small to count anyway
    (steps(1, 1), steps(0, 5, errors=5), "c0 grounded 1/1 to 0/5 errored"),
    (steps(5), "PP" + "S" * 3, "c0 grounded 5/5 to 2/5 errored"),      # the scorer crashed, not the task
    (steps(5, 5), steps(2, 5, errors=2)[::-1], "c0 grounded 5/5 to 2/5 errored"),
]


@pytest.mark.parametrize("before, after, move", ERRORED)
def test_a_change_that_only_errors_explain_is_not_counted(before, after, move):
    cmp = compared([before], [after])
    assert counted(cmp) == NOTHING
    # One case is also the whole suite, so an errored move is one for the total too.
    assert moves(cmp.within_noise)[-1] == move
    case, name, first, _, last, *label = move.split()
    back = compared([after], [before])
    assert counted(back) == NOTHING
    assert moves(back.within_noise)[-1] == " ".join([case, name, last, "to", first, *label])


@pytest.mark.parametrize("before, after, listed", [
    (steps(1), steps(0, errors=5), ["c0 grounded 1/5 to 0/5"]),
    (steps(0), steps(0, errors=5), []),
])
def test_a_change_too_small_to_count_gets_no_label_when_the_errors_would_count(before, after, listed):
    assert moves(compared([before], [after]).within_noise) == listed


def test_a_change_beyond_the_errors_still_counts():
    assert counted(compared([FULL], [steps(1, errors=1)])) == (["c0"], [], [], [])
    assert counted(compared([steps(1, errors=1)], [FULL])) == ([], ["c0"], [], [])


def test_errored_trials_are_taken_as_passes_in_both_runs():
    # 3 errored trials in each: taken as passes in one run only, neither change would be an errored one.
    cmp = compared([steps(2, 10, errors=3)], [steps(6, 10, errors=3)])
    assert counted(cmp) == ([], ["c0"], [], [])
    cmp = compared([steps(6, 10, errors=3)], [steps(2, 10, errors=3)])
    assert counted(cmp) == (["c0"], [], [], [])


def test_a_trial_that_passed_and_errored_counts_once():
    # c0 loses 3 trials for good. Counting its J trials twice would make up for them.
    cmp = compared([FULL], ["JJFFF"])
    assert counted(cmp) == (["c0"], [], [], [])
    assert cmp.regressions[0].counts[0].candidate.errored == 2


def test_the_errored_rule_needs_the_same_direction():
    # With its errors taken as passes, 2/5 is 5/5: a gain, though without a margin it would count.
    cmp = compared([steps(3)], [steps(2, errors=3)], thresholds=ALWAYS)
    assert counted(cmp) == NOTHING
    assert moves(cmp.within_noise) == ["total grounded 3/5 to 2/5 errored", "c0 grounded 3/5 to 2/5 errored"]


def test_an_errored_case_does_not_hide_the_suite_drop():
    cmp = compared([FULL] * 4, [steps(2, errors=2)] + [LESS_2] * 3)
    assert counted(cmp) == ([], [], ["total grounded 20/20 to 11/20"], [])
    assert moves(cmp.within_noise)[0] == "c0 grounded 5/5 to 2/5 errored"


def test_an_errored_suite_change_gets_one_line():
    errored = steps(3, errors=2)
    cmp = compared([FULL] * 4, [errored] * 4)
    assert counted(cmp) == NOTHING
    assert moves(cmp.within_noise) == ["total grounded 20/20 to 12/20 errored",
                                       *(f"c{i} grounded 5/5 to 3/5" for i in range(4))]
    cmp = compared([errored] * 4, [FULL] * 4)
    assert counted(cmp) == NOTHING
    assert moves(cmp.within_noise)[0] == "total grounded 12/20 to 20/20 errored"


def test_an_errored_suite_change_gets_no_line_beside_a_case_that_counted():
    errored = steps(3, errors=2)
    cmp = compared([FULL] * 4, [LESS_3] + [errored] * 3)
    assert counted(cmp) == (["c0"], [], [], [])
    assert moves(cmp.within_noise) == [f"c{i} grounded 5/5 to 3/5" for i in range(1, 4)]
    # A case that counted the other way does not hide it.
    cmp = compared([LESS_3] + [FULL] * 5, [FULL] + [errored] * 5)
    assert counted(cmp) == ([], ["c0"], [], [])
    assert moves(cmp.within_noise)[0] == "total grounded 27/30 to 20/30 errored"


def test_with_one_trial_errors_still_count_as_before():
    cmp = compared(["P", "F"], ["E", "P"])
    assert counted(cmp) == (["c0"], ["c1"], [], [])
    assert cmp.within_noise == []
    assert "1 of 1 regression(s) are errors, not worse answers" in " ".join(cmp.warnings())


def test_above_one_trial_no_warning_calls_regressions_errors():
    cmp = compared([FULL], [steps(0, errors=1)])
    assert counted(cmp)[0] == ["c0"]
    assert cmp.regressions[0].candidate.error is not None  # the first failed trial is the errored one
    assert cmp.warnings() == []


@pytest.mark.parametrize("thresholds, margin", [
    ({"grounded": 1.0}, False), ({"grounded": 1}, False), ({"grounded:pass_rate": 1.0}, False),
    ({"grounded:pass^k": 1.0}, False), ({"grounded": 0.99}, True), ({"grounded:pass^k": 0.99}, True),
    ({"grounded:pass@k": 1.0}, True), ({"grounded:mean": 1.0}, True), ({"case": 1.0}, True),
    ({"case:pass^k": 1.0}, True), ({"other": 1.0}, True), ({}, True), (None, True),
    ({"grounded:mean": 0.5, "grounded:pass^k": 1.0}, False),
])
def test_a_scorer_that_must_always_pass_has_no_margin(thresholds, margin):
    scorers = grade(), grade("other", "PF")
    down = compared([FULL], [LESS_1], *scorers, thresholds=thresholds)
    up = compared([LESS_1], [FULL], *scorers, thresholds=thresholds)
    assert counted(down) == (NOTHING if margin else (["c0"], [], [], []))
    assert counted(up) == (NOTHING if margin else ([], ["c0"], [], []))


def test_a_case_threshold_is_not_one_for_a_scorer_called_case():
    assert counted(compared([FULL], [LESS_1], grade("case"), thresholds={"case": 1.0})) == NOTHING


def test_the_candidates_thresholds_decide():
    strict, plain = graded({"c0": FULL}, thresholds=ALWAYS), graded({"c0": LESS_1}, thresholds={})
    assert counted(compare_runs(strict, plain)) == NOTHING
    strict, plain = graded({"c0": LESS_1}, thresholds=ALWAYS), graded({"c0": FULL}, thresholds={})
    assert counted(compare_runs(plain, strict)) == (["c0"], [], [], [])


def test_the_suite_check_has_no_margin_for_a_scorer_that_must_always_pass():
    # c0 lost only an errored trial and c1 lost none, so no case counts. The total still fell.
    before, after = [FULL, steps(4, errors=1)], [steps(4, errors=1), steps(4)]  # 9/10, then 8/10
    assert counted(compared(before, after, thresholds=ALWAYS)) == ([], [], ["total grounded 9/10 to 8/10"], [])
    assert counted(compared(after, before, thresholds=ALWAYS)) == ([], [], [], ["total grounded 8/10 to 9/10"])
    assert counted(compared(before, after)) == NOTHING


@pytest.mark.parametrize("before, after, result", [
    ([steps(8, 9)], [steps(10, 18)], (["c0"], [], [], [])),
    ([steps(8, 9)], [steps(11, 18)], NOTHING),
    ([steps(5)] * 4, [steps(7, 10)] * 4, ([], [], ["total grounded 20/20 to 28/40"], [])),
    ([steps(5)] * 4, [steps(8, 10)] * 4, NOTHING),
    ([steps(5)], [steps(10, 10)], NOTHING),
])
def test_runs_with_different_trials_compare_rates(before, after, result):
    assert counted(compared(before, after)) == result


def test_an_equal_rate_with_different_trials_is_no_move():
    assert compared([steps(3)], [steps(6, 10)]).within_noise == []


def test_without_a_margin_any_lower_rate_counts_with_different_trials():
    assert counted(compared([FULL], [steps(9, 10)], thresholds=ALWAYS)) == (["c0"], [], [], [])
    assert counted(compared([steps(9, 10)], [FULL], thresholds=ALWAYS)) == ([], ["c0"], [], [])


def test_moves_within_noise_go_from_the_largest_drop_to_the_smallest_gain():
    a, b = grade("a", "PA"), grade("b", "PB")
    before = ["PPPPP", "PPPPP", "FFFFF", "FFFFF", "PPPPP", "PPPPP"]
    after = ["PPPPF", "PPPFF", "PFFFF", "PPFFF", "PPPPB", "PPPFF"]
    assert moves(compared(before, after, a, b).within_noise) == [
        "c1 a 5/5 to 3/5", "c1 b 5/5 to 3/5", "c5 a 5/5 to 3/5", "c5 b 5/5 to 3/5",
        "c0 a 5/5 to 4/5", "c0 b 5/5 to 4/5", "c4 a 5/5 to 4/5",
        "c3 a 0/5 to 2/5", "c3 b 0/5 to 2/5", "c2 a 0/5 to 1/5", "c2 b 0/5 to 1/5"]
    # Rates, not trials lost: 1 of 5 is a larger drop than 1 of 10.
    cmp = compared([steps(5), steps(5)], [steps(9, 10), steps(8, 10)])
    assert moves(cmp.within_noise) == ["c1 grounded 5/5 to 8/10", "c0 grounded 5/5 to 9/10"]


def test_cases_in_only_one_run_are_listed_once():
    cmp = compared({"old": FULL, "c0": FULL}, {"c0": FULL, "new": FULL})
    assert (cmp.only_in_baseline, cmp.only_in_candidate, cmp.n_shared) == (["old"], ["new"], 1)
    text = " ".join(cmp.warnings())
    assert "1 case(s) are only in the baseline." in text and "1 case(s) are only in the candidate." in text
    assert "cover only the 1 shared ids" in text


def test_a_different_trial_count_is_a_warning():
    (warning,) = compared([steps(5)], [steps(10, 10)]).warnings()
    assert warning == ("The baseline ran 5 trials per case and the candidate 10, so pass rates are compared in "
                       "place of pass counts, with the margin of the smaller number of trials.")
    assert "ran 1 trial per case and the candidate 5," in compared(["P"], [FULL]).warnings()[0]
    assert compared([FULL], [FULL]).warnings() == []


# ---- saved thresholds, the baseline and exit codes -----------------------

def run_saved(tmp_path, plan, *flags, trials=5, scorers="[ExactMatch()]", **more):
    """``evalkit run`` on a plan, saved beside the earlier runs of this test. Returns the exit code."""
    folder = tmp_path / f"spec{len(list(tmp_path.glob('spec*')))}"
    folder.mkdir()
    plan = plan_of(plan)
    # One errored trial is not what these tests are about.
    spec = write_spec(folder, scripted(plan, scorers, trials=trials, **{"max_error_rate": 1.0, **more}))
    return main(["run", spec, "-o", str(tmp_path / "out"), "-q", *flags])


def saved_dirs(tmp_path):
    return sorted((tmp_path / "out" / "e0").iterdir())


def last_report(tmp_path):
    return (saved_dirs(tmp_path)[-1] / "report.md").read_text(encoding="utf-8")


def saved_config(tmp_path):
    return json.loads((saved_dirs(tmp_path)[-1] / "run.json").read_text())["config"]


@pytest.mark.parametrize("thresholds, flags, saved", [
    ({}, [], {}),
    ({"exact_match": 0.5}, [], {"exact_match": 0.5}),
    ({}, ["--fail-under", "case=0.2"], {"case": 0.2}),
    ({"exact_match": 0.5, "case": 0.1}, ["--fail-under", "exact_match=0.4"], {"exact_match": 0.4, "case": 0.1}),
])
def test_a_run_saves_its_merged_thresholds(tmp_path, capsys, thresholds, flags, saved):
    assert run_saved(tmp_path, ["PPPPP"], *flags, thresholds=thresholds) == 0
    assert saved_config(tmp_path)["thresholds"] == saved


REGRESSION = "--fail-on-regression"


@pytest.mark.parametrize("after, code, fail_lines", [
    ([LESS_3, FULL, FULL, FULL], 1, ["1 case(s) regressed against {base}"]),
    ([LESS_2] * 4, 1, ["exact_match fell from 20/20 to 12/20 across all cases against {base}"]),
    ([LESS_2, LESS_2, FULL, FULL], 0, []),
    ([steps(3, errors=2)] * 4, 0, []),
    ([steps(2, errors=2), FULL, FULL, FULL], 0, []),
    ([FULL] * 4, 0, []),
])
def test_fail_on_regression(tmp_path, capsys, after, code, fail_lines):
    assert run_saved(tmp_path, [FULL] * 4) == 0
    capsys.readouterr()
    assert run_saved(tmp_path, after, REGRESSION) == code
    base, cand = saved_dirs(tmp_path)
    assert capsys.readouterr().err.splitlines() == [f"FAIL e0: {line.format(base=base.name)}" for line in fail_lines]
    assert main(["compare", str(base), str(cand), REGRESSION]) == code
    # Without the flag a regression fails nothing, and an improvement never does.
    assert main(["compare", str(base), str(cand)]) == 0
    assert main(["compare", str(cand), str(base), REGRESSION]) == 0
    assert run_saved(tmp_path, after, "--baseline", str(base)) == 0


def fail_block(text):
    """The report's list of failed checks, with its heading."""
    return [line for block in re.findall(r"^\*\*FAIL\.\*\*.*(?:\n.+)*", text, re.M) for line in block.splitlines()]


@pytest.mark.parametrize("after, pass_rate, regression", [
    ([LESS_3, FULL, FULL, FULL], "85.0%", "1 case(s) regressed against {base}"),
    ([LESS_2] * 4, "60.0%", "exact_match fell from 20/20 to 12/20 across all cases against {base}"),
])
def test_the_report_lists_the_regressions_that_failed_the_run(tmp_path, capsys, after, pass_rate, regression):
    run_saved(tmp_path, [FULL] * 4)
    capsys.readouterr()
    assert run_saved(tmp_path, after, REGRESSION, "--fail-under", "exact_match=0.99") == 1
    base, cand = saved_dirs(tmp_path)
    regression = regression.format(base=base.name)
    problems = [f"exact_match: pass rate {pass_rate} is below the threshold 99.0%", regression]
    assert capsys.readouterr().err.splitlines() == [f"FAIL e0: {problem}" for problem in problems]
    heading = "**FAIL.** Checks that failed:"
    assert fail_block(last_report(tmp_path)) == [heading, *(f"- {problem}" for problem in problems)]
    # evalkit compare checks no thresholds.
    assert main(["compare", str(base), str(cand), REGRESSION]) == 1
    assert fail_block(capsys.readouterr().out) == [heading, f"- {regression}"]
    assert main(["compare", str(base), str(cand)]) == 0
    assert "FAIL" not in capsys.readouterr().out


def test_a_regressed_case_and_a_total_that_fell_are_both_listed(tmp_path, capsys):
    base, cand = (graded(plan_of(scripts), A, B).save(tmp_path)
                  for scripts in ([FULL] * 4, ["AABBB"] + ["AAPPP"] * 3))
    assert main(["compare", str(base), str(cand), REGRESSION]) == 1
    # Scorer a loses 3 of 5 trials on c0. Scorer b loses 2 on every case, so only its total counts.
    assert fail_block(capsys.readouterr().out) == [
        "**FAIL.** Checks that failed:",
        f"- 1 case(s) regressed against {base.name}",
        f"- b fell from 20/20 to 12/20 across all cases against {base.name}"]


def test_a_renamed_baseline_is_named_by_its_run_id(tmp_path, capsys):
    run_saved(tmp_path, [FULL])
    (saved,) = saved_dirs(tmp_path)
    renamed = saved.rename(tmp_path / "main")
    capsys.readouterr()
    assert run_saved(tmp_path, [LESS_3], REGRESSION, "--baseline", str(renamed)) == 1
    problem = f"1 case(s) regressed against {saved.name}"
    assert capsys.readouterr().err == f"FAIL e0: {problem}\n"
    assert fail_block(last_report(tmp_path)) == ["**FAIL.** Checks that failed:", f"- {problem}"]


@pytest.mark.parametrize("thresholds, code, verdict", [
    ({"exact_match": 1.0}, 1, "**Worse.** No single case regressed, but across all cases exact_match fell from "
                              "9/10 to 8/10."),
    ({}, 0, "**Within noise.** Some pass counts changed, none by enough to count."),
])
def test_a_total_without_a_margin_fails_on_one_lost_trial(tmp_path, capsys, thresholds, code, verdict):
    run_saved(tmp_path, [FULL, steps(4, errors=1)], thresholds=thresholds)
    run_saved(tmp_path, [steps(4, errors=1), steps(4)], thresholds=thresholds)
    base, cand = saved_dirs(tmp_path)
    capsys.readouterr()
    assert main(["compare", str(base), str(cand), REGRESSION]) == code
    assert capsys.readouterr().out.splitlines()[2] == verdict


def test_a_better_total_passes_fail_on_regression(tmp_path, capsys):
    assert run_saved(tmp_path, [LESS_2] * 4) == 0
    assert run_saved(tmp_path, [FULL] * 4, REGRESSION) == 0
    assert capsys.readouterr().err == ""
    assert "**Better.**" in last_report(tmp_path)


def test_each_scorers_drop_has_its_own_fail_line(tmp_path, capsys):
    scorers = "[ExactMatch(name='a'), ExactMatch(name='b')]"
    assert run_saved(tmp_path, [FULL] * 4, scorers=scorers) == 0
    assert run_saved(tmp_path, [LESS_2] * 4, REGRESSION, scorers=scorers) == 1
    base = saved_dirs(tmp_path)[0].name
    assert capsys.readouterr().err.splitlines() == [
        f"FAIL e0: {name} fell from 20/20 to 12/20 across all cases against {base}" for name in "ab"]


def test_the_terminal_names_a_total_that_counted(tmp_path, capsys):
    run_saved(tmp_path, [FULL] * 4)
    capsys.readouterr()
    run_saved(tmp_path, [LESS_2] * 4)
    out = capsys.readouterr().out.splitlines()
    at = out.index(f"vs {saved_dirs(tmp_path)[0].name}: 0 improved, 0 regressed")
    assert out[at + 1:at + 3] == ["  exact_match fell from 20/20 to 12/20 across all cases", "  exact_match: -40.0 pts"]
    run_saved(tmp_path, [FULL] * 4)
    assert "\n  exact_match rose from 12/20 to 20/20 across all cases\n" in capsys.readouterr().out


@pytest.mark.parametrize("thresholds, flags, code", [
    ({"exact_match": 1.0}, [], 1),
    ({}, ["--fail-under", "exact_match=1.0"], 1),
    ({"exact_match": 1.0}, ["--fail-under", "exact_match=0.9"], 0),
    ({"exact_match": 0.9}, [], 0),
])
def test_one_lost_trial_fails_a_scorer_that_must_always_pass(tmp_path, capsys, thresholds, flags, code):
    # 19/20 is 95%, so a 0.9 threshold holds and only the comparison can fail the run.
    assert run_saved(tmp_path, [FULL] * 4, thresholds=thresholds) == 0
    capsys.readouterr()
    assert run_saved(tmp_path, [LESS_1] + [FULL] * 3, REGRESSION, *flags, thresholds=thresholds) == code
    base, cand = saved_dirs(tmp_path)
    assert (f"FAIL e0: 1 case(s) regressed against {base.name}\n" in capsys.readouterr().err) == bool(code)
    assert main(["compare", str(base), str(cand), REGRESSION]) == code


@pytest.mark.parametrize("strict, code", [("baseline", 0), ("candidate", 1)])
def test_only_the_candidates_saved_thresholds_remove_the_margin(tmp_path, capsys, strict, code):
    limits = {"thresholds": {"exact_match:pass^k": 1.0}}
    run_saved(tmp_path, [FULL], **(limits if strict == "baseline" else {}))
    run_saved(tmp_path, [LESS_1], **(limits if strict == "candidate" else {}))
    base, cand = saved_dirs(tmp_path)
    assert main(["compare", str(base), str(cand), REGRESSION]) == code


def test_the_automatic_baseline_has_the_same_number_of_trials(tmp_path, capsys):
    for trials in (1, 5, 5):
        run_saved(tmp_path, [FULL], "--no-baseline", trials=trials)
    one, _, five = (d.name for d in saved_dirs(tmp_path))
    capsys.readouterr()
    run_saved(tmp_path, [FULL], trials=1)
    assert f"vs {one}:" in capsys.readouterr().out
    run_saved(tmp_path, [FULL], trials=5)
    assert f"vs {five}:" in capsys.readouterr().out
    run_saved(tmp_path, [FULL], trials=3)
    assert "No previous run to compare against" in capsys.readouterr().out


def test_a_run_saved_before_trials_is_no_baseline_for_several(tmp_path, capsys):
    shutil.copytree(OLD_RUNS[0], tmp_path / "words" / OLD_RUNS[0].name)
    assert main(["run", str(BEFORE / "spec.py"), "--tag", "smoke", "--max-error-rate", "1", "-q",
                 "--trials", "2", "-o", str(tmp_path)]) == 0
    assert "No previous run to compare against" in capsys.readouterr().out


def test_an_explicit_baseline_with_other_trials_compares_rates(tmp_path, capsys):
    run_saved(tmp_path, [FULL])
    base = str(saved_dirs(tmp_path)[0])
    capsys.readouterr()
    assert run_saved(tmp_path, [steps(7, 10)], REGRESSION, "--baseline", base, trials=10) == 0
    assert run_saved(tmp_path, [steps(5, 10)], REGRESSION, "--baseline", base, trials=10) == 1
    assert "> ⚠ The baseline ran 5 trials per case and the candidate 10, so" in last_report(tmp_path)


def test_a_candidate_saved_without_thresholds_gets_the_margin(tmp_path, capsys):
    run_saved(tmp_path, [FULL], thresholds={"exact_match": 1.0})
    run_saved(tmp_path, [LESS_1], thresholds={"exact_match": 1.0})
    base, cand = saved_dirs(tmp_path)
    assert main(["compare", str(base), str(cand), REGRESSION]) == 1
    meta = json.loads((cand / "run.json").read_text())
    del meta["config"]["thresholds"]
    (cand / "run.json").write_text(json.dumps(meta))
    assert main(["compare", str(base), str(cand), REGRESSION]) == 0


# ---- the comparison report above one trial -------------------------------

def compared_text(before, after, *scorers, thresholds=None, **options):
    return render_comparison(compared(before, after, *scorers, thresholds=thresholds), **options)


def headline(text):
    return text.splitlines()[2]


A, B = grade("a", "PA"), grade("b", "PB")
NOT_ONE_CASE = "No single case regressed, but across all cases"
REVIEW = "Review the regressions before shipping."


@pytest.mark.parametrize("before, after, scorers, words", [
    ([FULL], [LESS_3], [], "**Worse.** 1 case(s) regressed and none improved."),
    ([LESS_3], [FULL], [], "**Better.** 1 case(s) improved and none regressed."),
    ([FULL, LESS_3], [LESS_3, FULL], [], f"**Mixed.** 1 case(s) improved and 1 regressed. {REVIEW}"),
    ([FULL] * 4, [LESS_2] * 4, [], f"**Worse.** {NOT_ONE_CASE} grounded fell from 20/20 to 12/20."),
    ([LESS_2] * 4, [FULL] * 4, [],
     "**Better.** No single case improved, but across all cases grounded rose from 12/20 to 20/20."),
    ([LESS_3] + [FULL] * 5, [FULL] + [LESS_2] * 5, [],
     f"**Mixed.** 1 case(s) improved. {NOT_ONE_CASE} grounded fell from 27/30 to 20/30. {REVIEW}"),
    ([FULL] + [LESS_2] * 5, [LESS_3] + [FULL] * 5, [],
     "**Mixed.** 1 case(s) regressed. No single case improved, but across all cases grounded rose from "
     f"20/30 to 27/30. {REVIEW}"),
    (["PPPPP"] * 4, ["PPBFF"] + ["PPPAA"] * 3, [A, B],
     "**Worse.** 1 case(s) regressed and none improved. Across all cases, b fell from 20/20 to 12/20."),
    (["PPBFF"] + ["PPPAA"] * 3, ["PPPPP"] * 4, [A, B],
     "**Better.** 1 case(s) improved and none regressed. Across all cases, b rose from 12/20 to 20/20."),
    (["PPPPP"] * 4, ["PPPFF"] * 4, [A, B],
     f"**Worse.** {NOT_ONE_CASE} a fell from 20/20 to 12/20 and b fell from 20/20 to 12/20."),
    (["PPPAA"] * 4, ["PPPBB"] * 4, [A, B],
     "**Mixed.** No single case regressed or improved, but across all cases a fell from 20/20 to 12/20 and "
     f"b rose from 12/20 to 20/20. {REVIEW}"),
    ([FULL], [LESS_2], [], "**Within noise.** Some pass counts changed, none by enough to count."),
    ([LESS_2], [FULL], [], "**Within noise.** Some pass counts changed, none by enough to count."),
    ([FULL], [steps(2, errors=2)], [], "**Within noise.** Some pass counts changed, none by enough to count."),
    ([FULL], [steps(9, 10)], [], "**Within noise.** Some pass rates changed, none by enough to count."),
    ([LESS_2], ["FFPPP"], [], "**No change.** Every shared case has the same pass count on every scorer."),
    ([LESS_2], [steps(6, 10)], [], "**No change.** Every shared case has the same pass rate on every scorer."),
])
def test_the_headline(before, after, scorers, words):
    assert headline(compared_text(before, after, *scorers)) == words
    failed = headline(compared_text(before, after, *scorers, threshold_problems=["grounded: too low"]))
    assert failed == words + " The run still fails its checks." * words.startswith("**Within noise.**")


def test_the_headline_without_a_margin_in_the_suite_check():
    before, after = [FULL, steps(4, errors=1)], [steps(4, errors=1), steps(4)]
    assert headline(compared_text(before, after, thresholds=ALWAYS)) == (
        f"**Worse.** {NOT_ONE_CASE} grounded fell from 9/10 to 8/10.")
    assert headline(compared_text(before, after)).startswith("**Within noise.**")


def test_a_failed_threshold_fails_a_run_within_noise(tmp_path, capsys):
    run_saved(tmp_path, [FULL] * 4)
    capsys.readouterr()
    assert run_saved(tmp_path, [LESS_2] + [FULL] * 3, REGRESSION, "--fail-under", "exact_match=0.95") == 1
    problem = "exact_match: pass rate 90.0% is below the threshold 95.0%"
    assert capsys.readouterr().err == f"FAIL e0: {problem}\n"
    assert last_report(tmp_path).splitlines()[2:6] == [
        "**Within noise.** Some pass counts changed, none by enough to count. The run still fails its checks.",
        "", "**FAIL.** Checks that failed:", f"- {problem}"]
    # evalkit compare checks no thresholds.
    base, cand = saved_dirs(tmp_path)
    capsys.readouterr()
    assert main(["compare", str(base), str(cand)]) == 0
    assert "still fails" not in capsys.readouterr().out


def test_the_comparison_shows_the_rates_of_both_runs():
    # Each number differs from its neighbors, so none can stand in for another.
    before = ["PPPPP", "PPPPP", "PFFFF", "FFFFF"]  # grounded 11/20, pass@k 3/4, pass^k 2/4
    after = ["PPPPP", "BFFFF", "FFFFF", "FFFFF"]   # grounded 5/20, pass@k 1/4, pass^k 1/4
    cmp = compare_runs(graded(plan_of(before), grade(), grade("other", "PB")),
                       graded(plan_of(after), grade(), grade("new", "PB")))
    text = render_comparison(cmp)
    assert section(text, "Scores")[:8] == [
        "| scorer | baseline | candidate | Δ pts | baseline pass@k | candidate pass@k | baseline pass^k | "
        "candidate pass^k | regressed | improved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| grounded | 55.0% | 25.0% | −30.0 | 75.0% | 25.0% | 50.0% | 25.0% | 1 | 0 |",
        "| new | n/a | 30.0% | n/a | n/a | 50.0% | n/a | 25.0% | 0 | 0 |",
        "| other | 55.0% | n/a | n/a | 75.0% | n/a | 50.0% | n/a | 0 | 0 |",
        "| case verdict (average score ≥ 50%) | 55.0% | 30.0% | −25.0 | 75.0% | 50.0% | 50.0% | 25.0% | | |",
        "_Pass rates over all trials. Δ is in percentage points. The last two columns count cases._",
        "_k = 5, the trials per case. pass@k is the share of cases that passed at least one trial, pass^k the "
        "share that passed every trial._",
    ]


def test_the_comparison_says_when_k_differs():
    text = compared_text([FULL], [steps(10, 10)])
    assert ("_k is each run's own trials per case, 5 in the baseline and 10 in the candidate, so their pass@k and "
            "pass^k are not like for like. pass@k is the share of cases") in text


def test_the_comparison_gives_the_cases_and_trials_of_each_run():
    before, after = {"c0": FULL, "c1": FULL}, {"c0": steps(8, 10, errors=1)}
    text = compared_text(before, after)
    assert lines_with(text, "| cases ") == [
        "| cases | 2 cases, 5 trials each (10 trials) | 1 cases, 10 trials each (10 trials) |"]
    assert lines_with(text, "| trials passed ") + lines_with(text, "| trials with ") == [
        "| trials passed | 10 of 10 (100.0%) | 8 of 10 (80.0%) |",
        "| trials with errors | 0 (0.0%) | 1 (10.0%) |"]
    assert "cases with errors" not in text and "cases passed" not in text


@pytest.mark.parametrize("before, after", [(["P"], [FULL]), ([FULL], ["P"])])
def test_one_run_with_trials_is_enough_for_the_new_layout(before, after):
    text = compared_text(before, after)
    assert "| 1 cases |" in text and "| 1 cases, 5 trials each (5 trials) |" in text
    assert "candidate pass^k" in text


def test_scorers_that_fail_passing_trials_are_counted_in_trials():
    text = compared_text(["PPPPP"], ["PPPAA"], A, B)
    assert "Scorers that fail trials whose verdict passes:\n\n- b: fails 2 trials that pass overall\n" in text


def test_a_regressed_case_shows_its_counts_and_two_trials():
    text = compared_text(["FPPPP"], ["PAFFF"], A, B)
    assert section(text, "Regressions (1)") == [
        "A scorer lost more trials than chance would explain, or any trial if it must always pass. The outputs "
        "are from the first baseline trial that passed and the first candidate trial that failed.",
        "| id | trials passed | input | expected | baseline output | candidate output | candidate reason |",
        "|---|---|---|---|---|---|---|",
        "| `c0` | b 4/5 to 1/5 | `c0` | `right` | `P` | `A` |  |",
    ]


def test_an_improved_case_shows_its_counts_and_two_trials():
    text = compared_text(["PFFFF"], ["FPPPP"])
    assert section(text, "Improvements (1)") == [
        "A scorer gained more trials than chance would explain, or any trial if it must always pass. The outputs "
        "are from the first baseline trial that failed and the first candidate trial that passed.",
        "| id | trials passed | input | expected | baseline output | candidate output | candidate reason |",
        "|---|---|---|---|---|---|---|",
        "| `c0` | grounded 1/5 to 4/5 | `c0` | `right` | `F` | `P` |  |",
    ]


def test_regressions_stop_at_25_cases_and_say_so():
    for n, rows, last in [(25, 28, "| `c24` | grounded 5/5 to 2/5 |"), (26, 29, "_…and 1 more._")]:
        listed = section(compared_text([FULL] * n, [LESS_3] * n), f"Regressions ({n})")
        assert len(listed) == rows and listed[-1].startswith(last)


MOVED_HEAD = ["Pass counts that changed by too little to count, or only because trials errored. Largest drops first.",
              "| id | scorer | trials passed |", "|---|---|---|"]


def test_moved_within_noise_lists_counts_and_errored_trials():
    before = [FULL] * 4 + [steps(2, errors=3), steps(1, errors=3), steps(0)]
    after = [steps(2, errors=2), steps(2, errors=1), LESS_2, steps(3, errors=1), FULL, steps(4, errors=1), "PFFFF"]
    assert section(compared_text(before, after), "Moved within noise (7)") == [
        *MOVED_HEAD,
        "| `c0` | grounded | 5/5 to 2/5: 2 trials errored |",
        "| `c1` | grounded | 5/5 to 2/5: 1 trial errored |",
        "| `c2` | grounded | 5/5 to 3/5 |",
        "| `c3` | grounded | 5/5 to 3/5 |",  # one errored trial, but too small to count anyway
        "| `c4` | grounded | 2/5 to 5/5: 3 trials errored in the baseline |",
        "| `c5` | grounded | 1/5 to 4/5: 3 trials errored in the baseline and 1 in the candidate |",
        "| `c6` | grounded | 0/5 to 1/5 |",
    ]


def test_moved_within_noise_opens_with_the_errored_totals():
    errored = steps(3, errors=2)
    text = compared_text([FULL] * 4, [errored] * 4)
    assert section(text, "Moved within noise (5)") == [
        *MOVED_HEAD, "| all shared cases | grounded | 20/20 to 12/20: 8 trials errored |",
        *(f"| `c{i}` | grounded | 5/5 to 3/5 |" for i in range(4))]
    assert headline(text).startswith("**Within noise.**")


def test_nothing_moved_within_noise_means_no_section():
    for before, after in [([FULL], [FULL]), ([FULL], [LESS_3]), (["P"], ["F"])]:
        assert "Moved within noise" not in compared_text(before, after)


def test_moved_within_noise_stops_at_25_rows_and_says_so():
    before = [FULL] * 26
    after = [LESS_1] * 26
    rows = section(compared_text(before, after[:25] + [FULL]), "Moved within noise (25)")
    assert len(rows) == 28 and rows[-1] == "| `c24` | grounded | 5/5 to 4/5 |"
    # The last case has the largest drop, so it comes first and the last of the small ones is left out.
    with_errors = [steps(4, errors=1)] * 25 + [LESS_2]
    rows = section(compared_text(before, with_errors), "Moved within noise (27)")
    assert rows[3].startswith("| all shared cases |") and rows[4] == "| `c25` | grounded | 5/5 to 3/5 |"
    assert rows[-2:] == ["| `c22` | grounded | 5/5 to 4/5 |", "_…and 2 more in results.jsonl._"]
    rows = section(compared_text([FULL] * 26, [LESS_1] * 25 + [LESS_2]), "Moved within noise (26)")
    assert rows[-1] == "_…and 1 more in results.jsonl._" and len(rows) == 29


def test_still_failing_lists_each_case_once_with_its_failed_trials():
    before = ["PPPFF", FULL, FULL, "FFFFF", FULL]
    after = ["PFPFP", LESS_3, steps(2, errors=2), "FFFFF", FULL]
    text = compared_text(before, after)
    # c1 regressed, so it is not listed. c2 lost trials to errors, so it is in both lists.
    assert section(text, "Still failing (3)") == [
        "Cases whose verdict failed at least one trial in the candidate and that did not just regress.",
        "| id | trials failed | failing scorer(s) | candidate output |", "|---|---:|---|---|",
        "| `c0` | 2/5 | grounded | `F` |",
        "| `c2` | 3/5 | grounded, task error | `RuntimeError: script says stop` |",
        "| `c3` | 5/5 | grounded | `F` |",
    ]
    assert "| `c2` | grounded | 5/5 to 2/5: 2 trials errored |" in section(text, "Moved within noise (1)")


def test_an_improved_case_that_still_fails_some_trials_is_in_both_lists():
    text = compared_text([steps(0)], [steps(3)])
    assert lines_with(text, ("## Improvements", "## Still")) == ["## Improvements (1)", "## Still failing (1)"]
    assert section(text, "Improvements (1)")[-1].startswith("| `c0` | grounded 0/5 to 3/5 |")
    assert section(text, "Still failing (1)")[-1] == "| `c0` | 2/5 | grounded | `F` |"


def test_still_failing_names_only_scorers_that_failed_a_failed_trial():
    # A passing verdict needs one of the two, so b's failures on A trials are not why c0 fails.
    plan = {"c0": "AAAAF", "c1": "AAAAA", "c2": "BBBBE"}
    runs = [Runner(play_steps(plan), [A, B, grade("never", "")], trials=5, weights={"never": 0}, required=["a"])
            .run(cases(*plan)) for _ in range(2)]
    assert section(render_comparison(compare_runs(*runs)), "Still failing (2)")[3:] == [
        "| `c0` | 1/5 | a, b, never | `F` |",
        "| `c2` | 5/5 | a, never, task error | `B` |",
    ]


def test_still_failing_says_when_only_the_average_was_low():
    half_right = [scorer(name="half", blocking=False)(lambda ex, out: Score("half", 0.4, passed=True))]
    runs = [Runner(play_steps({"c0": "PP"}), half_right, trials=2).run(cases("c0")) for _ in range(2)]
    assert section(render_comparison(compare_runs(*runs)), "Still failing (1)")[-1] == (
        "| `c0` | 2/2 | average below threshold | `P` |")


def test_still_failing_stops_at_25_cases_and_says_so():
    for n, rows, last in [(25, 28, "| `c24` | 5/5 |"), (26, 29, "_…and 1 more._")]:
        plan = [steps(0)] * n
        listed = section(compared_text(plan, plan), f"Still failing ({n})")
        assert len(listed) == rows and listed[-1].startswith(last)


def test_evalkit_compare_prints_the_report_evalkit_run_saved(tmp_path, capsys):
    run_saved(tmp_path, [FULL] * 4)
    run_saved(tmp_path, [LESS_2] * 4)
    base, cand = saved_dirs(tmp_path)
    capsys.readouterr()
    assert main(["compare", str(base), str(cand)]) == 0
    untimed = [line for line in capsys.readouterr().out.splitlines() if "| duration" not in line]
    assert untimed == [line for line in last_report(tmp_path).splitlines() if "| duration" not in line]
