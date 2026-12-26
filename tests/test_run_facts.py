"""Run facts: what an eval records about a run, and what evalkit makes of it in a comparison."""
import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from evalkit import Dataset, Eval, ExactMatch, Example, Runner, RunResult, compare_runs, render_comparison, render_run
from evalkit.cli import main
from evalkit.compare import FactChange

# The task and the facts leave a line in a file for each call, so a test can tell what ran, and when.
EVAL_FILE = '''
import sys
from pathlib import Path
from evalkit import Dataset, Eval, ExactMatch, Example

def log(line):
    with Path(__file__).with_name("log").open("a") as f:
        f.write(line + "\\n")

def task(text):
    log("task")
    return "wrong" if text in {wrong} else text

cases = Dataset([Example(id=c, input=c, expected=c) for c in "abcd"])
{evals}
'''


def evalkit_run(folder, *evals, flags=(), wrong=""):
    """``evalkit run`` on evals given as (options, code before it), saved in ``folder / "runs"``. Returns the exit code.

    evalkit loads an eval file once per process, so each call writes a new one.
    """
    home = folder / f"evals{len(list(folder.glob('evals*')))}"
    home.mkdir()
    text = "\n".join(f"{before}\ne{i} = Eval('e{i}', cases, task, [ExactMatch()], {options})"
                     for i, (options, before) in enumerate(evals))
    (home / "evals.py").write_text(EVAL_FILE.format(wrong=set(wrong) or "()", evals=text))
    return main(["run", str(home / "evals.py"), "-o", str(folder / "runs"), "-q", *flags])


def log(folder):
    """What the newest eval file logged."""
    path = folder / f"evals{len(list(folder.glob('evals*'))) - 1}" / "log"
    return path.read_text().splitlines() if path.exists() else []


def save_as(folder, name, *args, **options):
    """``evalkit_run`` on one eval, with ``name`` as the id of the saved run. Ids that evalkit makes in the same
    millisecond sort at random, so a test in which the order of runs matters sets them."""
    home = folder / "runs" / "e0"
    before = set(home.glob("*"))
    code = evalkit_run(folder, *args, **options)
    [saved] = set(home.glob("*")) - before
    meta = json.loads((saved / "run.json").read_text())
    (saved / "run.json").write_text(json.dumps({**meta, "run_id": name}))
    return code, saved.rename(home / name)


def facts(options, before="", match=()):
    return f"run_facts={options}, match_facts={match!r}", before


def config(run_dir):
    return json.loads((run_dir / "run.json").read_text())["config"]


def report(run_dir):
    return (run_dir / "report.md").read_text(encoding="utf-8")


def section(text, heading):
    """The lines of one section of a report, without blank ones, or [] when it has no such section."""
    _, found, rest = text.partition(f"\n## {heading}\n")
    return [line for line in rest.split("\n## ")[0].splitlines() if line] if found else []


# ---- recording them ------------------------------------------------------

@pytest.mark.parametrize("given", [
    facts("{'prompt': 'p1', 'empty': ''}"),
    facts("read_facts", "def read_facts():\n    return {'prompt': 'p1', 'empty': ''}"),
    facts("MappingProxyType({'prompt': 'p1', 'empty': ''})", "from types import MappingProxyType"),
], ids=["mapping", "function", "read-only mapping"])
def test_a_run_saves_its_facts(tmp_path, given):
    code, saved = save_as(tmp_path, "r1", given)
    assert code == 0 and config(saved)["run_facts"] == {"prompt": "p1", "empty": ""}


def test_a_run_saves_the_names_of_the_facts_that_must_match(tmp_path):
    _, saved = save_as(tmp_path, "r1", facts("{'prompt': 'p1', 'judge': 'small'}", match=("judge", "prompt", "judge")))
    assert config(saved)["match_facts"] == ["judge", "prompt"]


def test_the_two_options_are_the_last_of_eval():
    assert [f.name for f in dataclasses.fields(Eval)][-3:] == ["trials", "run_facts", "match_facts"]


def test_an_eval_without_facts_saves_no_word_about_them(tmp_path):
    _, saved = save_as(tmp_path, "r1", ("", ""))
    assert not {"run_facts", "match_facts"} & set(config(saved))


SETS_UP_IN_RUNNER = """
class Prepared(Eval):
    def runner(self, **overrides):
        made = super().runner(**overrides)
        self.prompt = f"set up for {self.name}"
        log(f"runner {self.name}")
        return made

    def read_facts(self):
        log(f"facts {self.name}")
        return {"prompt": self.prompt}

for name in "pq":
    globals()[name] = Prepared(name, cases, task, [ExactMatch()], trials=3)
    globals()[name].run_facts = globals()[name].read_facts
"""


def test_the_function_is_called_once_per_eval_after_its_runner_and_before_any_task(tmp_path):
    assert evalkit_run(tmp_path, ("", SETS_UP_IN_RUNNER), flags=["-e", "p", "-e", "q"]) == 0
    lines = log(tmp_path)
    assert lines[:4] == ["runner p", "facts p", "runner q", "facts q"]
    assert lines[4:] == ["task"] * (2 * 4 * 3)
    for name in "pq":
        [saved] = (tmp_path / "runs" / name).iterdir()
        assert config(saved)["run_facts"] == {"prompt": f"set up for {name}"}


def test_only_evalkit_run_calls_the_function(tmp_path, capsys):
    given = facts("read_facts", "def read_facts():\n    log('facts')\n    return {'prompt': 'p1'}")
    _, saved = save_as(tmp_path, "r1", given)
    assert log(tmp_path).count("facts") == 1
    spec = str(tmp_path / "evals0" / "evals.py")
    for command in (["list", spec], ["report", str(saved)], ["compare", str(saved), str(saved)]):
        assert main(command) == 0
    assert log(tmp_path).count("facts") == 1


def raising(line):
    return facts("read_facts", f"def read_facts():\n    {line}")


FACT_ERRORS = {
    "no mapping": (facts("['prompt']"), "run_facts must be a mapping of strings to strings, got list"),
    "function that returns nothing": (raising("pass"),
                                      "run_facts must be a mapping of strings to strings, got NoneType"),
    "value that is no string": (facts("{'prompt': 'p1', 'seed': 7}"),
                                "run_facts must be a mapping of strings to strings, but the value of 'seed' is int"),
    "key that is no string": (facts("{7: 'seed'}"),
                              "run_facts must be a mapping of strings to strings, but the key 7 is int"),
    "function that raises": (raising("{}['judge']"), "KeyError: 'judge'"),
    # evalkit's other setup steps let these two keep their own words, without the name of the eval.
    "function that raises ValueError": (raising("raise ValueError('no prompt')"), "ValueError: no prompt"),
    "function that misses a file": (raising("open('no-such-file')"),
                                    "FileNotFoundError: [Errno 2] No such file or directory: 'no-such-file'"),
    "function that exits": (raising("sys.exit(0)"), "SystemExit: 0"),
    "names in a bare string": (facts("{'judge': 'small'}", match="judge"),
                               "match_facts must be a list of names, not a string; write ['judge']"),
    "a name that the facts lack": (
        facts("{'judge': 'small', 'prompt': 'p1'}", match=["judge", "rubric"]),
        "match_facts names 'rubric', which this run's facts lack (they have: judge, prompt)"),
    "names without facts": (("match_facts=['judge']", ""),
                            "match_facts names 'judge', which this run's facts lack (they have: none)"),
}


@pytest.mark.parametrize("given, message", FACT_ERRORS.values(), ids=FACT_ERRORS)
def test_wrong_facts_of_the_second_eval_exit_2_before_any_task(tmp_path, capsys, given, message):
    assert evalkit_run(tmp_path, ("", ""), given) == 2
    out, err = capsys.readouterr()
    assert out == "" and log(tmp_path) == [] and not (tmp_path / "runs").exists()
    *trace, last = err.splitlines()
    assert last == f"evalkit: error: Eval 'e1': {message}"
    # An error in the user's function or list comes with its traceback, and evalkit's own errors say it all in one line.
    assert bool(trace) == (not message.startswith(("run_facts", "match_facts")))
    assert all("evalkit/" not in line for line in trace if line.startswith("  File"))


def test_ctrl_c_stops_evalkit_while_it_reads_the_facts(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        evalkit_run(tmp_path, raising("raise KeyboardInterrupt"))
    assert log(tmp_path) == []


# Python reports each file that it opens and each folder that it lists to this hook.
WATCHED = """
import sys
def watch(event, args):
    if any(isinstance(a, str) and a.startswith(sys.argv[1]) for a in args):
        print("touched", event, args, file=sys.stderr)
sys.addaudithook(watch)
from evalkit.cli import main
sys.exit(main(sys.argv[2:]))
"""


def test_a_fact_that_names_a_file_is_only_text(tmp_path):
    named = tmp_path / "named"
    named.mkdir()
    (named / "rubric.txt").write_text("first rubric")
    values = {"rubric": str(named / "rubric.txt"), "folder": str(named)}
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")}
    (tmp_path / "evals.py").write_text(EVAL_FILE.format(
        wrong="()", evals=f"e0 = Eval('e0', cases, task, [ExactMatch()], run_facts={values})"))
    for _ in range(2):
        done = subprocess.run([sys.executable, "-c", WATCHED, str(named), "run", str(tmp_path / "evals.py"), "-q", "-o",
                               str(tmp_path / "runs")], capture_output=True, text=True, encoding="utf-8", env=env)
        assert (done.returncode, done.stderr) == (0, "")
        # What the value names has changed by the second run, and the value has not.
        (named / "rubric.txt").write_text("second rubric")
    saved = list((tmp_path / "runs" / "e0").iterdir())
    assert [config(run)["run_facts"] for run in saved] == [values, values]
    assert not any("What changed" in report(run) for run in saved)


# ---- showing what changed ------------------------------------------------

CHANGED = "What changed since the baseline"
TABLE = ["| fact | baseline | candidate |", "|---|---|---|"]


def run_with(**given):
    """A run made in Python, with these settings in its config."""
    run = Runner(str, [ExactMatch()]).run(Dataset([Example(id="a", input="a", expected="a")]))
    run.config.update(given)
    return run


def test_the_report_lists_each_fact_that_differs_with_both_values(tmp_path, capsys):
    _, first = save_as(tmp_path, "r1", facts("{'same': 'x', 'prompt': 'p1', 'dropped': 'old', 'note': ''}"))
    _, second = save_as(tmp_path, "r2", facts("{'same': 'x', 'new': 'n', 'prompt': 'p2', 'note': 'n'}"))
    text = report(second)
    assert section(text, CHANGED) == [
        *TABLE, "| `new` | not saved | `n` |", "| `prompt` | `p1` | `p2` |", "| `note` | empty | `n` |",
        "| `dropped` | `old` | not saved |"]
    # Near the top: after the verdict and the two runs, and before the scores.
    assert text.index("**No change.**") < text.index(f"## {CHANGED}") < text.index("## Scores")
    capsys.readouterr()
    assert main(["compare", str(first), str(second)]) == 0
    assert section(capsys.readouterr().out, CHANGED) == section(text, CHANGED)


@pytest.mark.parametrize("before, after", [
    ({}, {}), ({"run_facts": {"prompt": "p1"}}, {"run_facts": {"prompt": "p1"}})])
def test_without_a_fact_that_differs_there_is_no_such_section(before, after):
    assert CHANGED not in render_comparison(compare_runs(run_with(**before), run_with(**after)))


def test_the_report_shows_a_fact_in_full():
    long, odd = "sha256:" + "0123456789abcdef" * 20, "two\nlines | and `ticks`"
    text = render_comparison(compare_runs(run_with(run_facts={"rubric": long, "odd": "x"}),
                                          run_with(run_facts={"rubric": long + "0", "odd": odd})))
    assert section(text, CHANGED) == [
        *TABLE, f"| `rubric` | `{long}` | `{long}0` |", r"| `odd` | `x` | `two\nlines \| and 'ticks'` |"]


# ---- choosing the baseline -----------------------------------------------

def judged(judge, match=("judge",), **more):
    return facts({"judge": judge, **more}, match=match)


FIRST_RUN = "No previous run to compare against; this run is now the baseline."


def passed_over(text):
    return [line for line in text.splitlines() if line.startswith("Passed over")]


def new_run(folder, capsys, *args, **options):
    """What the next run says about its baseline, its line on the runs passed over, and its exit code."""
    capsys.readouterr()
    code, saved = save_as(folder, "r9", *args, **options)
    out = capsys.readouterr().out
    # The report has the same line as the terminal.
    assert passed_over(report(saved)) == passed_over(out)
    assert all(f"\n\n{line}\n\n" in report(saved) for line in passed_over(out))
    [baseline] = [line for line in out.splitlines() if line.startswith(("vs ", "No previous run"))]
    return baseline, passed_over(out), code


PASSED_OVER = {
    "none": ([("r1", judged("small"))], "vs r1", []),
    "one differs": ([("r1", judged("small")), ("r2", judged("large"))], "vs r1",
                    ["Passed over 1 run newer than the baseline: judge differs."]),
    "one saved none": ([("r1", judged("small")), ("r2", ("", ""))], "vs r1",
                       ["Passed over 1 run newer than the baseline: it saved no run facts."]),
    "one lacks it": ([("r1", judged("small")), ("r2", facts("{'prompt': 'p1'}"))], "vs r1",
                     ["Passed over 1 run newer than the baseline: judge is missing."]),
    "several": ([("r1", judged("small")), ("r2", judged("large")), ("r3", ("", "")), ("r4", judged("huge")),
                 ("r5", facts("{'prompt': 'p1'}"))], "vs r1",
                ["Passed over 4 runs newer than the baseline: judge differs in 2, judge is missing in 1, 1 saved no "
                 "run facts."]),
    "an older one is not counted": ([("r1", judged("large")), ("r2", judged("small"))], "vs r2", []),
    "no comparable run": ([("r1", judged("large"))], FIRST_RUN, ["Passed over 1 earlier run: judge differs."]),
    "no comparable runs": ([("r1", ("", "")), ("r2", ("", ""))], FIRST_RUN,
                           ["Passed over 2 earlier runs: 2 saved no run facts."]),
}


@pytest.mark.parametrize("earlier, baseline, line", PASSED_OVER.values(), ids=PASSED_OVER)
def test_the_baseline_is_the_newest_run_whose_named_facts_are_equal(tmp_path, capsys, earlier, baseline, line):
    for name, given in earlier:
        save_as(tmp_path, name, given)
    says, over, code = new_run(tmp_path, capsys, judged("small"))
    assert (says.partition(":")[0] if says.startswith("vs") else says, over, code) == (baseline, line, 0)


def test_each_named_fact_that_differs_is_a_reason(tmp_path, capsys):
    both = ("judge", "rubric")
    save_as(tmp_path, "r1", judged("small", rubric="x"))
    save_as(tmp_path, "r2", judged("large", rubric="y"))
    assert new_run(tmp_path, capsys, judged("small", match=both, rubric="y"))[:2] == (
        FIRST_RUN, ["Passed over 2 earlier runs: judge differs in 1, rubric differs in 1."])


def test_only_runs_that_would_qualify_without_facts_are_counted(tmp_path, capsys):
    save_as(tmp_path, "r1", judged("large"), flags=["--limit", "2"])
    save_as(tmp_path, "r2", judged("large"), flags=["--trials", "2"])
    failing = "def fail(text):\n    raise ValueError('no answer')\ntask = fail"
    save_as(tmp_path, "r3", (judged("large")[0], failing))
    assert new_run(tmp_path, capsys, judged("small"))[:2] == (FIRST_RUN, [])


def test_the_exit_code_does_not_change_when_no_run_is_comparable(tmp_path, capsys):
    save_as(tmp_path, "r1", judged("large"))
    says, over, code = new_run(tmp_path, capsys, judged("small"), flags=["--fail-on-regression"], wrong="ab")
    assert (says, len(over), code) == (FIRST_RUN, 1, 0)
    assert report(tmp_path / "runs" / "e0" / "r9").startswith("# Eval report: e0\n\nPassed over 1 earlier run")


@pytest.mark.parametrize("given", [facts("{'judge': 'small'}"), ("", "")])
def test_without_match_facts_every_run_is_compared(tmp_path, capsys, given):
    save_as(tmp_path, "r1", judged("large"))
    says, over, _ = new_run(tmp_path, capsys, given, wrong="a")
    assert (says, over) == ("vs r1: 0 improved, 1 regressed", [])


# ---- two runs that can't be compared -------------------------------------

COMPARED = ["Better.", "Worse.", "Mixed.", "Within noise", "No change", "Δ", "## Regressions", "## Improvements",
            "## Moved within noise", "## Still failing", "regressed", "FAIL", CHANGED]
RUBRIC = {"rubric": "sha|1", "prompt": "p2"}


def assert_not_comparable(text, new):
    """The report on two runs with other judges says so, and goes on with the new run alone."""
    lines = text.splitlines()
    assert lines[0] == "# Eval comparison: e0" and lines[2].startswith("**Not comparable.** ")
    assert lines[4:8] == [*TABLE, "| `judge` | `large` | `small` |", r"| `rubric` | not saved | `sha\|1` |"]
    assert "\nSo there is no verdict against the baseline, `r1`. " in text
    assert [words for words in COMPARED if words in text] == []
    own = render_run(RunResult.load(new)).splitlines()[2:]
    assert lines[-len(own):] == own and "| exact_match | 50.0% | 50.0% | 2/4 | 0 |" in own


@pytest.fixture
def two_judges(tmp_path, capsys):
    """The folders of two runs with other judges. The new one names its judge and its rubric."""
    save_as(tmp_path, "r1", judged("large", prompt="p1"), wrong="cd")
    save_as(tmp_path, "r2", judged("small", match=("judge", "rubric"), **RUBRIC), wrong="ab",
            flags=["--no-baseline"])
    capsys.readouterr()
    return tmp_path / "runs" / "e0" / "r1", tmp_path / "runs" / "e0" / "r2"


SAID = ["judge is 'large' in the baseline and 'small' in the candidate",
        "rubric is not saved in the baseline and 'sha|1' in the candidate"]


def test_a_baseline_with_another_judge_is_not_comparable(tmp_path, capsys, two_judges):
    old, _ = two_judges
    code, new = save_as(tmp_path, "r3", judged("small", match=("judge", "rubric"), **RUBRIC), wrong="ab",
                        flags=["--baseline", str(old)])
    lines = capsys.readouterr().out.splitlines()
    at = lines.index("vs r1: not comparable")
    assert code == 0 and lines[at + 1:at + 3] == [f"  {said}" for said in SAID]
    assert not any("improved" in line or "pts" in line for line in lines)
    text = report(new)
    # The run id was set after the report was written.
    assert_not_comparable(text.replace(text.split("- **Run:** `")[1].split("`")[0], "r3"), new)


def test_compare_says_not_comparable_by_the_candidates_names(tmp_path, capsys, two_judges):
    old, new = two_judges
    assert main(["compare", str(old), str(new)]) == 0
    text, err = capsys.readouterr()
    assert_not_comparable(text, new)
    assert err == "" and text == render_comparison(compare_runs(RunResult.load(old), RunResult.load(new)))
    # The other way round, the candidate names only its judge.
    assert main(["compare", str(new), str(old)]) == 0
    text = capsys.readouterr().out
    assert "| `judge` | `small` | `large` |" in text and "rubric" not in text


def test_a_name_that_neither_run_has_is_not_comparable():
    runs = run_with(run_facts={"prompt": "p1"}), run_with(run_facts={"prompt": "p1"}, match_facts=["judge"])
    comparison = compare_runs(*runs)
    assert not comparison.comparable
    assert "| `judge` | not saved | not saved |" in render_comparison(comparison)
    assert str(FactChange("judge", "", None)) == "judge is '' in the baseline and not saved in the candidate"


def test_with_the_flag_a_baseline_that_is_not_comparable_exits_2_before_any_task(tmp_path, capsys, two_judges):
    old, _ = two_judges
    # The first eval names nothing, so it could be compared. The second one stops it too.
    second = judged("small", match=("judge", "rubric"), **RUBRIC)
    assert evalkit_run(tmp_path, ("", ""), second, flags=["--baseline", str(old), "--fail-on-regression"]) == 2
    out, err = capsys.readouterr()
    assert out == "" and log(tmp_path) == [] and not (tmp_path / "runs" / "e1").exists()
    assert err == (f"evalkit: error: Eval 'e1': --fail-on-regression can't check against {old}, which is not "
                   f"comparable: {'; '.join(SAID)}\n")


def test_with_the_flag_compare_gives_the_report_first_and_exits_2(tmp_path, capsys, two_judges):
    old, new = two_judges
    error = (f"evalkit: error: --fail-on-regression can't check against {old}, which is not comparable: "
             f"{'; '.join(SAID)}\n")
    assert main(["compare", str(old), str(new), "--fail-on-regression"]) == 2
    text, err = capsys.readouterr()
    assert_not_comparable(text, new)
    assert err == error
    saved = tmp_path / "compared.md"
    assert main(["compare", str(old), str(new), "--fail-on-regression", "-o", str(saved)]) == 2
    assert capsys.readouterr() == (f"Report: {saved}\n", error) and saved.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("flags, before, problem", [
    (["--fail-under", "exact_match=0.9"], "", "exact_match: pass rate 50.0% is below the threshold 90.0%"),
    ([], "def fail(text):\n    raise ValueError('no answer')\ntask = fail", "Every task failed: "),
])
def test_other_checks_still_fail_a_run_that_is_not_comparable(tmp_path, capsys, two_judges, flags, before, problem):
    old, _ = two_judges
    code, new = save_as(tmp_path, "r3", (judged("small")[0], before), wrong="ab",
                        flags=["--baseline", str(old), *flags])
    out, err = capsys.readouterr()
    assert code == 1 and "vs r1: not comparable" in out and err.startswith(f"FAIL e0: {problem}")
    text = report(new)
    assert text.index("**Not comparable.**") < text.index("**FAIL.** Checks that failed:") < text.index("## Scores")
    assert f"- {problem}" in text


def test_a_run_that_is_not_comparable_keeps_its_own_error_limit(tmp_path, capsys, two_judges):
    old, _ = two_judges
    fails_once = "def fail_on_a(text):\n    return text if text != 'a' else {}['a']\ntask = fail_on_a"
    code, new = save_as(tmp_path, "r3", (judged("small")[0], fails_once),
                        flags=["--baseline", str(old), "--max-error-rate", "0.5"])
    capsys.readouterr()
    assert code == 0 and main(["compare", str(old), str(new)]) == 0
    for text in (report(new), capsys.readouterr().out):
        assert "**Not comparable.**" in text and "within the 50% limit" in text and "Don't trust" not in text


def test_equal_named_facts_compare_and_show_the_others(tmp_path, capsys, two_judges):
    _, old = two_judges
    same_judge = judged("small", match=("judge", "rubric"), rubric="sha|1", prompt="p3")
    code, new = save_as(tmp_path, "r3", same_judge, flags=["--baseline", str(old), "--fail-on-regression"])
    assert code == 0 and "vs r2: 2 improved, 0 regressed" in capsys.readouterr().out
    assert section(report(new), CHANGED) == [*TABLE, "| `prompt` | `p2` | `p3` |"]


# ---- runs saved before evalkit had facts ---------------------------------

BEFORE = Path(__file__).parent / "fixtures" / "before_trials"
OLD_RUN = sorted((BEFORE / "saved").iterdir())[0]
SAME_EVAL = """from dataclasses import replace
from evalkit import load_evals
words = replace(load_evals({spec!r})[0], run_facts={{"judge": "small"}}, match_facts={match})
"""


@pytest.mark.parametrize("match, says, over", [
    ((), f"vs {OLD_RUN.name}: 1 improved, 1 regressed", []),
    (("judge",), FIRST_RUN, ["Passed over 1 earlier run: it saved no run facts."])])
def test_an_old_run_compares_unless_a_fact_must_match(tmp_path, monkeypatch, capsys, match, says, over):
    monkeypatch.setenv("WRONG", "regresses")
    shutil.copytree(OLD_RUN, tmp_path / "runs" / "words" / OLD_RUN.name)
    (tmp_path / "evals.py").write_text(SAME_EVAL.format(spec=str(BEFORE / "spec.py"), match=match))
    assert main(["run", str(tmp_path / "evals.py"), "--tag", "smoke", "--max-error-rate", "1", "-q",
                 "-o", str(tmp_path / "runs")]) == 0
    out = capsys.readouterr().out
    assert says in out.splitlines() and passed_over(out) == over
