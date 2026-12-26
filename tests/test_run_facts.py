"""Run facts: what an eval records about a run, and what evalkit makes of it in a comparison."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from evalkit import Dataset, Eval, ExactMatch, Example, Runner, compare_runs, render_comparison
from evalkit.cli import main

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


def facts(options, before=""):
    return f"run_facts={options}", before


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
], ids=["mapping", "function"])
def test_a_run_saves_its_facts(tmp_path, given):
    code, saved = save_as(tmp_path, "r1", given)
    assert code == 0 and config(saved)["run_facts"] == {"prompt": "p1", "empty": ""}


def test_an_eval_without_facts_saves_no_word_about_them(tmp_path):
    _, saved = save_as(tmp_path, "r1", ("", ""))
    assert not {"run_facts", "match_facts"} & set(config(saved))


SETS_UP_IN_RUNNER = """
class Prepared(Eval):
    def runner(self, **overrides):
        made = super().runner(**overrides)
        self.prompt = "set up"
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
        assert config(saved)["run_facts"] == {"prompt": "set up"}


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
    "function that returns nothing": (raising("pass"), "run_facts must be a mapping of strings to strings, got NoneType"),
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
}


@pytest.mark.parametrize("given, message", FACT_ERRORS.values(), ids=FACT_ERRORS)
def test_wrong_facts_of_the_second_eval_exit_2_before_any_task(tmp_path, capsys, given, message):
    assert evalkit_run(tmp_path, ("", ""), given) == 2
    out, err = capsys.readouterr()
    assert out == "" and log(tmp_path) == [] and not (tmp_path / "runs").exists()
    *trace, last = err.splitlines()
    assert last == f"evalkit: error: Eval 'e1': {message}"
    # An error in the user's function comes with its traceback, and evalkit's own errors say it all in one line.
    assert bool(trace) == (not message.startswith("run_facts"))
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
