import json
import os
import re
import sys
import textwrap
from pathlib import Path

import pytest

from evalkit import (Contains, Dataset, dataset_from_records, Eval, ExactMatch, Example, FatalTaskError, RegexMatch,
                     Runner, RunResult, SpecError, compare_runs, load_evals, render_comparison, render_run, scorer)
from evalkit.cli import main

DS = dataset_from_records([{"id": f"c{i}", "input": i, "expected": str(i)} for i in range(6)])


def run_with(answers, ds=DS):
    """A run whose task returns answers[input] (or the right answer)."""
    return Runner(lambda x: answers.get(x, str(x)), [ExactMatch(), RegexMatch(r"\d+")]).run(ds)


def test_compare_finds_regressions_improvements_and_deltas():
    base = run_with({0: "wrong", 1: "wrong"})
    cand = run_with({1: "wrong", 2: "x", 3: "y"})
    cmp = compare_runs(base, cand)
    assert [c.id for c in cmp.improvements] == ["c0"]
    assert [c.id for c in cmp.regressions] == ["c2", "c3"]
    assert cmp.regressions[0].scorers == ("exact_match", "regex_match")
    d = cmp.scorers["exact_match"]
    assert d.pass_rate_delta == pytest.approx(-1 / 6)
    assert (d.n_regressed, d.n_improved) == (2, 1)
    assert cmp.same_dataset and not cmp.warnings()


def test_compare_warns_on_different_datasets_and_scorers():
    base = run_with({}, DS[:4])
    cand = Runner(str, [ExactMatch(), RegexMatch("x", name="new")]).run(DS[2:])
    cmp = compare_runs(base, cand)
    text = " ".join(cmp.warnings())
    assert "datasets differ" in text and "only in the baseline" in text
    assert "New scorer(s) with no baseline: new" in text
    assert cmp.only_in_baseline == ["c0", "c1"]


def four_and_five_cases():
    """Two runs that share 3 cases: 1 is only in the first run, 2 only in the second."""
    return run_with({}, DS[:4]), run_with({}, DS[1:])


def test_the_dataset_warnings_do_not_swap_the_runs():
    base, cand = four_and_five_cases()
    assert compare_runs(base, cand).warnings() == [
        f"The datasets differ (fingerprints {base.dataset_fingerprint[:12]} vs {cand.dataset_fingerprint[:12]}). "
        "Case changes cover only the 3 shared ids; score deltas are over each run's full dataset.",
        "1 case(s) are only in the baseline.",
        "2 case(s) are only in the candidate."]


def test_the_comparison_header_does_not_swap_the_runs():
    base, cand = four_and_five_cases()
    base.config.update(eval="old", selection={"limit": 4})
    cand.config.update(eval="new", selection={"tags": ["core"]})
    base.duration_s, cand.duration_s = 1.5, 2.5
    header = render_comparison(compare_runs(base, cand)).split("|---|---|---|\n")[1].split("\n\n")[0]
    assert header.splitlines() == [
        "| eval | old | new |",
        f"| run | `{base.run_id}` | `{cand.run_id}` |",
        "| cases | 4 | 5 |",
        "| selection | first 4 | tagged core |",
        "| cases with errors | 0 (0.0%) | 0 (0.0%) |",
        "| duration | 1.5s | 2.5s |"]


def test_the_warning_counts_the_regressions_that_are_errors():
    def task(x):
        if x == 0:
            raise ValueError("bad input")
        return "wrong" if x < 3 else str(x)
    cand = Runner(task, [ExactMatch(), RegexMatch(r"\d+")]).run(DS)
    assert compare_runs(run_with({}), cand).warnings() == [
        "1 of 3 regression(s) are errors, not worse answers. Check the Errors section before reading them as "
        "quality changes."]


def test_the_warning_counts_scorer_errors_as_errors():
    @scorer
    def strict(example, output):
        if output == "unreadable":
            raise ValueError("can't read the output")
        return output == example.expected
    base, cand = (Runner(lambda x: answers.get(x, str(x)), strict).run(DS)
                  for answers in ({}, {0: "unreadable", 1: "wrong", 2: "wrong"}))
    assert compare_runs(base, cand).warnings() == [
        "1 of 3 regression(s) are errors, not worse answers. Check the Errors section before reading them as "
        "quality changes."]


def test_the_warning_names_a_scorer_that_is_gone():
    cand = Runner(str, ExactMatch()).run(DS)
    assert compare_runs(run_with({}), cand).warnings() == ["Scorer(s) missing from the candidate: regex_match."]


def test_reports_are_deterministic_and_actionable(tmp_path):
    base, cand = run_with({0: "a|b\nc"}), run_with({1: "nope"})
    first = render_comparison(compare_runs(base, cand))
    assert first == render_comparison(compare_runs(base, cand))
    assert first.splitlines()[2].startswith("**Mixed.** 1 case(s) improved and 1 regressed")
    assert "## Regressions (1)" in first and "## Improvements (1)" in first
    run_report = render_run(base)
    assert "## Failing `exact_match` (1)" in run_report
    assert r"`a\|b\nc`" in run_report  # pipes escaped, newline visible, table intact


def test_comparison_names_scorers_that_fail_cases_that_pass_overall():
    base = Runner(lambda x: str(x) if x < 4 else "nope", [ExactMatch(), Contains()]).run(DS)
    cand = Runner(lambda x: f"It's {x}." if x < 4 else "nope", [ExactMatch(), Contains()]).run(DS)
    text = render_comparison(compare_runs(base, cand))
    assert "- exact_match: fails 4 cases that pass overall" in text
    assert "contains: fails" not in text
    assert "## Still failing (2)" in text  # c4 and c5 fail their verdict in both runs

    base = Runner(str, [ExactMatch(), Contains()]).run(DS)
    one = Runner(lambda x: f"It's {x}." if x == 0 else str(x), [ExactMatch(), Contains()]).run(DS)
    assert "- exact_match: fails 1 case that passes overall" in render_comparison(compare_runs(base, one))


def test_save_load_round_trip_preserves_comparison(tmp_path):
    base, cand = run_with({0: "bad"}), run_with({})
    loaded = RunResult.load(base.save(tmp_path))
    assert loaded.summary() == base.summary()
    assert [c.id for c in compare_runs(loaded, cand).improvements] == ["c0"]
    with pytest.raises(FileNotFoundError, match="not a saved evalkit run"):
        RunResult.load(tmp_path)


SPEC = '''
from evalkit import Eval, ExactMatch, FatalTaskError
import os

def task(x):
    if os.environ.get("BREAK") == "all":
        raise FatalTaskError("no key")
    broken = os.environ.get("BREAK", "")
    return "wrong" if x["id"] in broken.split(",") else x["expected"]

good = Eval(name="demo", dataset="data.jsonl", task=task, scorers=[ExactMatch()],
            runner_options={"pass_example": False, "retries": 3, "backoff_s": 5},
            thresholds={"exact_match": 0.5})
'''


@pytest.fixture
def spec(tmp_path, monkeypatch):
    lines = [json.dumps({"id": f"r{i}", "input": {"id": f"r{i}", "expected": f"a{i}"},
                         "expected": f"a{i}"}) for i in range(4)]
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "data.jsonl").write_text("\n".join(lines))
    (tmp_path / "evals" / "spec.py").write_text(textwrap.dedent(SPEC))
    monkeypatch.chdir(tmp_path)  # dataset path must resolve against the spec, not the cwd
    return tmp_path / "evals" / "spec.py"


def test_load_evals(spec):
    (ev,) = load_evals(str(spec))
    assert ev.name == "demo" and len(ev.load_dataset()) == 4
    assert load_evals(f"{spec}:good")[0] is ev
    with pytest.raises(SpecError, match="no attribute"):
        load_evals(f"{spec}:nope")
    with pytest.raises(SpecError, match="unknown scorers"):
        Eval(name="x", dataset=DS, task=str, scorers=[ExactMatch()], thresholds={"typo": 1})
    with pytest.raises(SpecError, match="name"):
        Eval(name="has space", dataset=DS, task=str, scorers=[ExactMatch()])


def test_cli_run_baseline_flow(spec, tmp_path, monkeypatch, capsys):
    out = str(tmp_path / "runs")
    assert main(["run", str(spec), "-o", out, "-q"]) == 0
    assert "now the baseline" in capsys.readouterr().out

    monkeypatch.setenv("BREAK", "r1")
    assert main(["run", str(spec), "-o", out, "-q"]) == 0  # regression alone doesn't fail by default
    assert "0 improved, 1 regressed" in capsys.readouterr().out
    assert main(["run", str(spec), "-o", out, "-q", "--fail-on-regression"]) == 0  # vs the r1 run: no change
    monkeypatch.setenv("BREAK", "r1,r2")
    assert main(["run", str(spec), "-o", out, "-q", "--fail-on-regression"]) == 1
    assert "1 case(s) regressed" in capsys.readouterr().err
    assert main(["run", str(spec), "-o", out, "-q", "--fail-under", "exact_match=0.9"]) == 1
    err = capsys.readouterr().err
    assert "below the threshold 90.0%" in err

    runs = sorted((tmp_path / "runs" / "demo").iterdir())
    report = (runs[-1] / "report.md").read_text()
    assert report.startswith("# Eval comparison: demo")


def test_cli_fatal_errors_dont_retry_and_dont_become_baseline(spec, tmp_path, monkeypatch, capsys):
    out = str(tmp_path / "runs")
    assert main(["run", str(spec), "-o", out, "-q"]) == 0
    monkeypatch.setenv("BREAK", "all")
    assert main(["run", str(spec), "-o", out, "-q"]) == 1  # retries=3, backoff 5s: would take >30s if retried
    assert "4 of 4 cases (100.0%) had errors" in capsys.readouterr().err
    monkeypatch.setenv("BREAK", "r0")
    main(["run", str(spec), "-o", out, "-q"])
    first = sorted((tmp_path / "runs" / "demo").iterdir())[0].name
    assert f"vs {first}" in capsys.readouterr().out  # skipped the all-failed run


def test_cli_compare_report_list_and_usage_errors(spec, tmp_path, monkeypatch, capsys):
    out = tmp_path / "runs"
    main(["run", str(spec), "-o", str(out), "--no-baseline", "-q"])
    monkeypatch.setenv("BREAK", "r2,r3")
    main(["run", str(spec), "-o", str(out), "--no-baseline", "-q"])
    a, b = sorted((out / "demo").iterdir())
    capsys.readouterr()

    assert main(["compare", str(a), str(b)]) == 0
    assert "## Regressions (2)" in capsys.readouterr().out
    assert main(["compare", str(a), str(b), "--fail-on-regression", "-o", str(tmp_path / "r.md")]) == 1
    assert capsys.readouterr().out == f"Report: {tmp_path / 'r.md'}\n"
    assert (tmp_path / "r.md").read_text().startswith("# Eval comparison")
    assert main(["report", str(b)]) == 0 and "Failing `exact_match` (2)" in capsys.readouterr().out
    assert main(["list", str(spec)]) == 0 and "demo" in capsys.readouterr().out
    assert main(["run", str(spec), "-e", "nope"]) == 2
    assert main(["run", str(spec), "--fail-under", "exact_match=2"]) == 2
    assert main(["run", "missing.py"]) == 2


# ---- an eval file that raises while it loads ------------------------------

# Two lines, so what a test adds to an eval file starts at line 3.
IMPORTS = """from evalkit import Dataset, Eval, ExactMatch, Example
DS = Dataset([Example(id="a", input="right", expected="right")])
"""
GOOD_EVAL = "good = Eval('good', DS, str, [ExactMatch()])\n"


def write_files(folder, files):
    for name, text in files.items():
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_bytes(text if isinstance(text, bytes) else text.encode())


def files_shown(err):
    """(file name, line) of each frame in the tracebacks in ``err``, in order."""
    return [(Path(file).name, int(line)) for file, line in re.findall(r'^  File "(.+)", line (\d+)', err, re.M)]


# What to load, the files, and the last line of stderr as a regex, in which DIR is the folder of the files. Python
# words some errors differently from version to version, so those keep only the stable part.
LOAD_ERRORS = {
    "syntax error": ("evals.py", {"evals.py": IMPORTS + "x = (\n"},
                     r"DIR/evals.py:3: SyntaxError: '\(' was never closed"),
    "not UTF-8": ("evals.py", {"evals.py": IMPORTS.encode() + b"x = '\xff'\n"},
                  r"DIR/evals.py:3: SyntaxError: .*(utf-8|UTF-8).*(?<!line 3\))"),
    "import that does not exist": ("evals.py", {"evals.py": IMPORTS + "import no_such_module\n"},
                                   "DIR/evals.py:3: ModuleNotFoundError: No module named 'no_such_module'"),
    "undefined name": ("evals.py", {"evals.py": IMPORTS + "x = undefined\n"},
                       "DIR/evals.py:3: NameError: name 'undefined' is not defined.*"),
    "misspelled option": (
        "evals.py", {"evals.py": IMPORTS + "x = Eval('x', DS, str, [ExactMatch()], threshold={})\n"},
        r"DIR/evals.py:3: TypeError: .*__init__\(\) got an unexpected keyword argument 'threshold'.*"),
    "not a scorer": ("evals.py", {"evals.py": IMPORTS + "x = Eval('x', DS, str, ['exact_match'])\n"},
                     "DIR/evals.py:3: AttributeError: 'str' object has no attribute 'name'.*"),
    "imported module raises": ("evals.py", {"evals.py": IMPORTS + "import raises_a\n",
                                            "raises_a.py": "\nraise RuntimeError('no config')\n"},
                               "DIR/evals.py:3: RuntimeError: no config"),
    "imported module has a syntax error": (
        "evals.py", {"evals.py": IMPORTS + "import broken_a\n", "broken_a.py": "\nx = (\n"},
        r"DIR/evals.py:3: SyntaxError: '\(' was never closed \(broken_a.py, line 2\)"),
    "sys.exit(0)": ("evals.py", {"evals.py": IMPORTS + GOOD_EVAL + "import sys\nsys.exit(0)\n"},
                    "DIR/evals.py:5: SystemExit: 0"),
    "sys.exit(0), one eval": ("evals.py:good", {"evals.py": IMPORTS + GOOD_EVAL + "import sys\nsys.exit(0)\n"},
                              "DIR/evals.py:5: SystemExit: 0"),
    "raise SystemExit": ("evals.py", {"evals.py": IMPORTS + "raise SystemExit\n"}, "DIR/evals.py:3: SystemExit"),
    "ValueError": ("evals.py", {"evals.py": IMPORTS + "raise ValueError('own')\n"},
                   "DIR/evals.py:3: ValueError: own"),
    "FileNotFoundError": (
        "evals.py", {"evals.py": IMPORTS + "open('no-such-file')\n"},
        r"DIR/evals.py:3: FileNotFoundError: \[Errno 2\] No such file or directory: 'no-such-file'"),
    "error of several lines": ("evals.py", {"evals.py": IMPORTS + "raise ValueError('one:\\n  two\\n')\n"},
                               "DIR/evals.py:3: ValueError: one: two"),
    "error whose text can't be made": (
        "evals.py", {"evals.py": IMPORTS + "class Odd(Exception):\n    __str__ = None\nraise Odd\n"},
        "DIR/evals.py:5: Odd"),
    "error that can't be changed": (
        "evals.py", {"evals.py": IMPORTS + "from dataclasses import dataclass\n@dataclass(frozen=True)\n"
                                           "class Odd(Exception):\n    code: int\nraise Odd(3)\n"},
        "DIR/evals.py:7: Odd: 3"),
    "error that can't be compared": (
        "evals.py", {"evals.py": IMPORTS + "class Odd(Exception):\n    def __eq__(self, other):\n        1 / 0\n"
                                           "try:\n    {}['a']\nexcept KeyError:\n    raise Odd('own')\n"},
        "DIR/evals.py:9: Odd: own"),
    "error whose text exits": (
        "evals.py", {"evals.py": IMPORTS + "class Odd(Exception):\n    def __str__(self):\n"
                                           "        raise SystemExit(0)\nraise Odd\n"},
        "DIR/evals.py:6: Odd"),
    "error outside Exception": (
        "evals.py", {"evals.py": IMPORTS + "import asyncio\nraise asyncio.CancelledError('stopped')\n"},
        "DIR/evals.py:4: CancelledError: stopped"),
    "error in a function of the file": (
        "evals.py", {"evals.py": IMPORTS + "def build():\n    raise ValueError('own')\nbuild()\n"},
        "DIR/evals.py:4: ValueError: own"),
    "module, import inside it": (
        "pkg_a.evals", {"pkg_a/__init__.py": "", "pkg_a/evals.py": "\nimport no_such_module\n"},
        "DIR/pkg_a/evals.py:2: ModuleNotFoundError: No module named 'no_such_module'"),
    "module, one eval": (
        "pkg_b.evals:good", {"pkg_b/__init__.py": "", "pkg_b/evals.py": "\nimport no_such_module\n"},
        "DIR/pkg_b/evals.py:2: ModuleNotFoundError: No module named 'no_such_module'"),
    "module, syntax error": ("pkg_c.evals", {"pkg_c/__init__.py": "", "pkg_c/evals.py": "\nx = (\n"},
                             r"DIR/pkg_c/evals.py:2: SyntaxError: '\(' was never closed"),
    "module, its package raises": (
        "pkg_d.evals", {"pkg_d/__init__.py": "\nraise ValueError('own')\n", "pkg_d/evals.py": ""},
        "DIR/pkg_d/__init__.py:2: ValueError: own"),
    "module that its package imports": (
        "pkg_e.evals",
        {"pkg_e/__init__.py": "from . import evals\n", "pkg_e/evals.py": "\nraise ValueError('own')\n"},
        "DIR/pkg_e/evals.py:2: ValueError: own"),
    "module that does not exist": ("pkg_f.evals", {"pkg_f/__init__.py": ""},
                                   "Can't import 'pkg_f.evals': No module named 'pkg_f.evals'"),
    "missing file": ("missing.py", {}, "Eval file not found: missing.py"),
    "SpecError": ("evals.py", {"evals.py": IMPORTS + "x = Eval('a b', DS, str, [ExactMatch()])\n"},
                  r"Eval name 'a b' must be letters, digits, '\.', '_' or '-'"),
    "DatasetError": ("evals.py", {"evals.py": IMPORTS + "Example('', 1)\n"},
                     "Example id must be a non-empty string, got ''"),
}


@pytest.mark.parametrize("command", ["run", "list"])
@pytest.mark.parametrize("ref, files, last_line", LOAD_ERRORS.values(), ids=LOAD_ERRORS)
def test_an_eval_file_that_does_not_load_exits_2(tmp_path, monkeypatch, capsys, command, ref, files, last_line):
    write_files(tmp_path, files)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path.resolve()))
    monkeypatch.delitem(sys.modules, ref.partition(".")[0], raising=False)  # the package, from the other command
    assert main([command, ref]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    folder = re.escape(str(tmp_path.resolve()))
    assert re.fullmatch("evalkit: error: " + last_line.replace("DIR", folder), err.splitlines()[-1])
    if last_line.startswith("DIR"):
        assert files_shown(err)
    else:  # evalkit's own errors say it all in one line
        assert len(err.splitlines()) == 1


@pytest.mark.parametrize("command", ["run", "list"])
def test_sys_exit_0_in_an_eval_file_is_not_a_pass(tmp_path, capsys, command):
    path = tmp_path / "exits.py"
    path.write_text(IMPORTS + GOOD_EVAL + "import sys\nsys.exit(0)\n")
    assert main([command, str(path)]) == 2
    out, err = capsys.readouterr()
    assert out == "" and err == (
        "Traceback (most recent call last):\n"
        f'  File "{path.resolve()}", line 5, in <module>\n'
        "    sys.exit(0)\n" + ("    ~~~~~~~~^^^\n" if "~~~" in err else "") +  # from Python 3.13
        "SystemExit: 0\n"
        f"evalkit: error: {path.resolve()}:5: SystemExit: 0\n")


def test_the_traceback_leads_to_the_module_that_raised(tmp_path, capsys):
    write_files(tmp_path, {"evals.py": IMPORTS + "import outer_a\n", "outer_a.py": "\nimport deep_a\n",
                           "deep_a.py": "\n\n\nraise RuntimeError('no config')\n"})
    assert main(["run", str(tmp_path / "evals.py")]) == 2
    err = capsys.readouterr().err
    assert files_shown(err) == [("evals.py", 3), ("outer_a.py", 2), ("deep_a.py", 4)]
    assert err.endswith(f"evalkit: error: {(tmp_path / 'evals.py').resolve()}:3: RuntimeError: no config\n")


@pytest.mark.parametrize("line", ["x = Eval('x', DS, str, ['exact_match'])", "x = ("])
def test_the_traceback_leaves_out_evalkits_own_files(tmp_path, capsys, line):
    (tmp_path / "evals.py").write_text(IMPORTS + line + "\n")
    assert main(["run", str(tmp_path / "evals.py")]) == 2
    assert files_shown(capsys.readouterr().err) == [("evals.py", 3)]


def test_the_traceback_shows_the_error_behind_the_error(tmp_path, capsys):
    (tmp_path / "evals.py").write_text(textwrap.dedent("""\
        import importlib
        try:
            importlib.import_module("no_such_module")
        except ImportError as e:
            raise RuntimeError("install it first") from e
        """))
    assert main(["run", str(tmp_path / "evals.py")]) == 2
    err = capsys.readouterr().err
    assert files_shown(err) == [("evals.py", 3), ("evals.py", 5)]
    assert "\nModuleNotFoundError: No module named 'no_such_module'\n" in err and "direct cause" in err
    assert err.endswith("evals.py:5: RuntimeError: install it first\n")


LINKED_ERRORS = {
    "raise from": ("""
        other = None
        try:
            importlib.import_module("no_such_module")
        except ImportError as e:
            other = e
        raise RuntimeError("own") from other
        """, [5, 8], "direct cause"),
    "raise inside except": ("""
        try:
            importlib.import_module("no_such_module")
        except ImportError:
            raise RuntimeError("own")
        """, [4, 6], "During handling"),
    "two errors that name each other": ("""
        one, two = RuntimeError("own"), RuntimeError("other")
        one.__cause__, two.__cause__ = two, one
        raise one
        """, [5], "direct cause"),
}


@pytest.mark.parametrize("text, lines, link", LINKED_ERRORS.values(), ids=LINKED_ERRORS)
def test_linked_errors_are_shown_without_importlibs_frames(tmp_path, capsys, text, lines, link):
    path = tmp_path / "evals.py"
    path.write_text("import importlib\n" + textwrap.dedent(text))
    assert main(["run", str(path)]) == 2
    err = capsys.readouterr().err
    assert files_shown(err) == [("evals.py", line) for line in lines] and link in err
    assert err.endswith(f"evals.py:{lines[-1]}: RuntimeError: own\n")


LEAVES_SYS_PATH = "import sys\nfrom pathlib import Path\nsys.path.remove(str(Path(__file__).parent))\n"


def test_an_eval_file_that_changes_sys_path_fails_the_same_way_twice(tmp_path, capsys):
    path = (tmp_path / "evals.py").resolve()
    path.write_text(IMPORTS + GOOD_EVAL + LEAVES_SYS_PATH + "sys.exit(0)\n")
    for _ in range(2):
        assert main(["list", str(path)]) == 2
        out, err = capsys.readouterr()
        assert out == "" and err.endswith(f"evalkit: error: {path}:7: SystemExit: 0\n")


def test_an_eval_file_can_change_sys_path(tmp_path, capsys):
    path = (tmp_path / "evals.py").resolve()
    path.write_text(IMPORTS + GOOD_EVAL + LEAVES_SYS_PATH)
    assert main(["list", str(path)]) == 0
    assert "good" in capsys.readouterr().out and str(path.parent) not in sys.path


@pytest.mark.parametrize("line", ["import sys; sys.exit(0)", "raise RuntimeError('no config')"])
def test_a_bad_eval_file_fails_the_same_way_twice(tmp_path, capsys, line):
    path = tmp_path / "evals.py"
    path.write_text(IMPORTS + GOOD_EVAL + line + "\n")
    assert main(["list", str(path)]) == 2
    first = capsys.readouterr()
    assert main(["list", str(path)]) == 2
    assert capsys.readouterr() == first


def test_ctrl_c_stops_evalkit_while_an_eval_file_loads(tmp_path):
    path = tmp_path / "evals.py"
    path.write_text(IMPORTS + GOOD_EVAL + "raise KeyboardInterrupt\n")
    for _ in range(2):  # the second time too: the half-loaded file is not kept
        with pytest.raises(KeyboardInterrupt):
            main(["list", str(path)])


def test_load_evals_raises_a_spec_error_caused_by_the_error_in_the_file(tmp_path):
    path = tmp_path / "evals.py"
    path.write_text(IMPORTS + "x = undefined\n")
    with pytest.raises(SpecError, match=r"evals\.py:3: NameError: name 'undefined' is not defined") as exc:
        load_evals(str(path))
    assert isinstance(exc.value.__cause__, NameError)


# ---- options that are checked after loading --------------------------------

# Two evals. The first one's task leaves a file behind, so a test can tell that it ran.
TWO_EVALS = """from asyncio import CancelledError
from pathlib import Path
from evalkit import Dataset, Eval, ExactMatch, Example, register_loader

def task(x):
    Path(__file__).with_name("task-ran").touch()
    return x

def load_crash(path):
    raise KeyError("crash")

def load_exit(path):
    raise SystemExit(0)

def load_cancelled(path):
    raise CancelledError("stopped")

def load_interrupted(path):
    raise KeyboardInterrupt

register_loader(".crash", load_crash)
register_loader(".exit", load_exit)
register_loader(".cancelled", load_cancelled)
register_loader(".interrupted", load_interrupted)
cases = Dataset([Example(id="a", input="x", expected="x", tags=["quick"])])
first = Eval("first", cases, task, [ExactMatch()])
second = Eval("second", SECOND)
"""
CASES = "Dataset([Example(id='b', input='x', expected='x')])"


def run_two_evals(tmp_path, second, *flags):
    path = tmp_path / "evals.py"
    path.write_text(TWO_EVALS.replace("SECOND", second))
    (tmp_path / "cases.jsonl").write_text('{"input": "x", "expected": "x"}\n')
    return main(["run", str(path), "-o", str(tmp_path / "runs"), "-q", *flags])


# The second eval's arguments, the kind and the text of the error as a regex, and the frames in the traceback.
OPTION_ERRORS = {
    "misspelled runner option": (
        f"{CASES}, task, [ExactMatch()], runner_options={{'concurency': 2}}",
        r"TypeError: .*__init__\(\) got an unexpected keyword argument 'concurency'.*", []),
    "misspelled dataset option": (
        "'cases.jsonl', task, [ExactMatch()], dataset_options={'input_feild': 'x'}",
        r"TypeError: .*\(\) got an unexpected keyword argument 'input_feild'.*", []),
    "runner option of the wrong type": (
        f"{CASES}, task, [ExactMatch()], runner_options={{'concurrency': '2'}}",
        "TypeError: '<' not supported .*", []),
    "scorer without a score method": (
        f"{CASES}, task, [type('Named', (), {{'name': 'named'}})()]", "TypeError: .* is not a Scorer: .*", []),
    "the user's dataset loader raises": (
        "'cases.crash', task, [ExactMatch()]", "KeyError: 'crash'", [("evals.py", 10)]),
    "the user's dataset loader exits": (
        "'cases.exit', task, [ExactMatch()]", "SystemExit: 0", [("evals.py", 13)]),
    "the user's dataset loader is cancelled": (
        "'cases.cancelled', task, [ExactMatch()]", "CancelledError: stopped", [("evals.py", 16)]),
}


@pytest.mark.parametrize("second, error, frames", OPTION_ERRORS.values(), ids=OPTION_ERRORS)
def test_a_wrong_option_of_the_second_eval_exits_2_before_any_task(tmp_path, capsys, second, error, frames):
    assert run_two_evals(tmp_path, second) == 2
    out, err = capsys.readouterr()
    assert out == "" and not (tmp_path / "task-ran").exists()
    assert re.fullmatch(f"evalkit: error: Eval 'second': {error}", err.splitlines()[-1])
    assert files_shown(err) == frames


@pytest.mark.parametrize("second, flags, message", [
    (f"{CASES}, task, [ExactMatch()]", ["--tag", "quick"],
     "Eval 'second': no cases are tagged quick (dataset has: no tags)"),
    ("'missing.jsonl', task, [ExactMatch()]", [], "[Errno 2] No such file or directory: 'DIR/missing.jsonl'"),
    (f"{CASES}, task, [ExactMatch()], runner_options={{'retries': -1}}", [], "retries must be >= 0"),
])
def test_an_error_of_the_second_eval_keeps_its_words_and_comes_before_any_task(tmp_path, capsys, second, flags,
                                                                               message):
    assert run_two_evals(tmp_path, second, *flags) == 2
    out, err = capsys.readouterr()
    assert out == "" and not (tmp_path / "task-ran").exists()
    assert err == f"evalkit: error: {message.replace('DIR', str(tmp_path.resolve()))}\n"


def test_ctrl_c_stops_evalkit_while_the_cases_load(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run_two_evals(tmp_path, "'cases.interrupted', task, [ExactMatch()]")
    assert not (tmp_path / "task-ran").exists()


def test_two_good_evals_each_run_on_their_own_cases(tmp_path, capsys):
    assert run_two_evals(tmp_path, f"{CASES}, task, [ExactMatch()]") == 0
    assert (tmp_path / "task-ran").exists()
    ids = {run.parent.name: [r.example.id for r in RunResult.load(run)] for run in (tmp_path / "runs").glob("*/*")}
    assert ids == {"first": ["a"], "second": ["b"]}


GOOD_SECOND = f"{CASES}, task, [ExactMatch()]"


def write_no_run(folder):
    """Things that ``--baseline`` can name and that are no saved run, by the reason that evalkit gives."""
    (folder / "file").write_text("text")
    for name, run, results in [("half", "{}", None), ("cut", '{"config": ', ""), ("other", "{}", "")]:
        (folder / name).mkdir()
        (folder / name / "run.json").write_text(run)
        if results is not None:
            (folder / name / "results.jsonl").write_text(results)


@pytest.mark.parametrize("name, reason", [
    ("nowhere", "missing run.json"), ("half", "missing results.jsonl"), ("file", "NotADirectoryError: .*"),
    ("cut", "JSONDecodeError: .*"), ("other", "KeyError: 'config'")])
def test_a_baseline_that_is_no_saved_run_exits_2_before_any_task(tmp_path, capsys, name, reason):
    write_no_run(tmp_path)
    assert run_two_evals(tmp_path, GOOD_SECOND, "--baseline", str(tmp_path / name)) == 2
    out, err = capsys.readouterr()
    assert out == "" and not (tmp_path / "task-ran").exists() and not (tmp_path / "runs").exists()
    folder = re.escape(str(tmp_path / name))
    assert re.fullmatch(rf"evalkit: error: Eval 'first': {folder} is not a saved evalkit run \({reason}\)\n", err)


def test_an_automatic_baseline_that_does_not_load_stops_the_evals_before_it_too(tmp_path, capsys):
    assert run_two_evals(tmp_path, GOOD_SECOND) == 0
    [saved] = (tmp_path / "runs" / "second").iterdir()
    (saved / "results.jsonl").unlink()
    (tmp_path / "task-ran").unlink()
    capsys.readouterr()
    assert run_two_evals(tmp_path, GOOD_SECOND) == 2
    out, err = capsys.readouterr()
    assert out == "" and not (tmp_path / "task-ran").exists()
    assert err == f"evalkit: error: Eval 'second': {saved} is not a saved evalkit run (missing results.jsonl)\n"


def test_no_baseline_compares_with_no_earlier_run(tmp_path, capsys):
    assert run_two_evals(tmp_path, GOOD_SECOND) == 0
    capsys.readouterr()
    # Without the flag, the same command does compare.
    for flags, compared, heading in (([], 2, "# Eval comparison: "), (["--no-baseline"], 0, "# Eval report: ")):
        assert run_two_evals(tmp_path, GOOD_SECOND, *flags) == 0
        lines = capsys.readouterr().out.splitlines()
        assert sum(line.startswith("vs ") for line in lines) == compared
        reports = [line.removeprefix("Report: ") for line in lines if line.startswith("Report: ")]
        assert [Path(path).read_text(encoding="utf-8").startswith(heading) for path in reports] == [True, True]


def test_the_baseline_is_loaded_before_the_first_task(tmp_path, capsys):
    path = tmp_path / "evals.py"
    path.write_text(IMPORTS + textwrap.dedent("""\
        import shutil
        from pathlib import Path

        def remove_earlier_runs(x):
            shutil.rmtree(Path(__file__).with_name("runs") / "tidy")
            return x

        tidy = Eval("tidy", DS, remove_earlier_runs, [ExactMatch()])
        """))
    run = Runner(str, [ExactMatch()], name="tidy").run(Dataset([Example(id="a", input="right", expected="right")]))
    saved = run.save(tmp_path / "runs" / "tidy")
    assert main(["run", str(path), "-o", str(tmp_path / "runs"), "-q"]) == 0
    assert not saved.exists() and f"vs {saved.name}: 0 improved, 0 regressed" in capsys.readouterr().out


@pytest.mark.parametrize("out, eval_name, reason", [
    ("file", "first", "Not a directory"), ("taken", "second", "File exists"),
    ("closed", "first", "Permission denied"), ("closed-eval", "second", "Permission denied")])
def test_an_out_folder_that_cannot_be_used_exits_2_before_any_task(tmp_path, capsys, out, eval_name, reason):
    (tmp_path / "file").write_text("text")
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "second").write_text("text")
    (tmp_path / "closed-eval" / "second").mkdir(parents=True)
    (tmp_path / "closed").mkdir()
    closed = {"closed": tmp_path / "closed", "closed-eval": tmp_path / "closed-eval" / "second"}
    for folder, mode in zip(closed.values(), (0, 0o500)):
        folder.chmod(mode)
    try:
        if out in closed and os.access(closed[out], os.W_OK):
            pytest.skip("this user can write to a folder without write permission, as root can")
        assert run_two_evals(tmp_path, GOOD_SECOND, "-o", str(tmp_path / out)) == 2
    finally:
        for folder in closed.values():
            folder.chmod(0o700)
    printed, err = capsys.readouterr()
    assert printed == "" and not (tmp_path / "task-ran").exists()
    assert err == (f"evalkit: error: Eval '{eval_name}': can't save runs in {tmp_path / out / eval_name}: {reason}\n")


def test_list_goes_on_when_a_dataset_loader_exits(tmp_path, capsys):
    path = tmp_path / "evals.py"
    path.write_text(TWO_EVALS.replace("SECOND", "'cases.exit', task, [ExactMatch()]")
                    + "third = Eval('third', cases, task, [ExactMatch()])\n")
    assert main(["list", str(path)]) == 0
    out, err = capsys.readouterr()
    assert "second  [scorers: exact_match]\n  dataset: error: 0\nthird  [scorers: exact_match]\n  cases: 1" in out
    assert err == ""


def test_list_does_not_check_the_options_of_the_runner_or_the_dataset(tmp_path, capsys):
    path = tmp_path / "evals.py"
    path.write_text(TWO_EVALS.replace("SECOND", "'missing.jsonl', task, [ExactMatch()], "
                                                "runner_options={'concurency': 2}"))
    assert main(["list", str(path)]) == 0
    out, err = capsys.readouterr()
    assert "second  [scorers: exact_match]\n  dataset: error: [Errno 2]" in out and err == ""


def test_limit_and_sample(spec, tmp_path, capsys):
    out = str(tmp_path / "runs")
    main(["run", str(spec), "-o", out, "-q", "--limit", "2"])
    assert "(2 examples" in capsys.readouterr().out
    main(["run", str(spec), "-o", out, "-q", "--sample", "3", "--no-baseline"])
    assert "(3 examples" in capsys.readouterr().out
    for flag in ("--limit", "--sample"):
        main(["run", str(spec), "-o", out, "-q", flag, "1", "--no-baseline"])
        assert "(1 examples" in capsys.readouterr().out


def test_fatal_task_error_is_exported():
    assert issubclass(FatalTaskError, Exception)


# ---- saved runs that evalkit can't read -----------------------------------

def saved_run(folder, name, **options):
    """A saved run of three cases, as evalkit writes it, with ``name`` as its id."""
    cases = Dataset([Example(id=c, input="x", expected="x") for c in "abc"])
    run = Runner(str, [ExactMatch()], name="second", **options).run(cases)
    run.run_id = name
    return run.save(folder)


def change(saved, file, edit):
    """Damage a saved run: replace the text of one of its files with what ``edit`` makes of it.

    evalkit writes ASCII only, so an edit can add a byte that is not UTF-8."""
    (saved / file).write_text(edit((saved / file).read_text()), encoding="latin-1")


def with_parts(text, **parts):
    return json.dumps({**json.loads(text), **parts})


def without_part(text, name):
    return json.dumps({key: value for key, value in json.loads(text).items() if key != name})


def in_last_line(edit):
    """An edit of the last line only."""
    def edit_text(text):
        *lines, last = text.splitlines()
        return "\n".join([*lines, edit(last)]) + "\n"
    return edit_text


# What is wrong with a saved run: the file, the edit that damages it, and the reason that evalkit gives.
UNREADABLE = {
    "run.json is {}": ("run.json", lambda text: "{}", "KeyError: 'config'"),
    "run.json has no config": ("run.json", lambda text: without_part(text, "config"), "KeyError: 'config'"),
    "run.json has no dataset": ("run.json", lambda text: without_part(text, "dataset"), "KeyError: 'dataset'"),
    "run.json is a list": (
        "run.json", lambda text: "[]", "TypeError: list indices must be integers or slices, not str"),
    "the config is null": (
        "run.json", lambda text: with_parts(text, config=None),
        "AttributeError: 'NoneType' object has no attribute 'get'"),
    "run.json is cut off": (
        "run.json", lambda text: text[:16],
        "JSONDecodeError: Unterminated string starting at: line 2 column 13 (char 14)"),
    "a result is a list": (
        "results.jsonl", in_last_line(lambda line: "[]"),
        "TypeError: list indices must be integers or slices, not str"),
    "a result has no scores": (
        "results.jsonl", in_last_line(lambda line: without_part(line, "scores")), "KeyError: 'scores'"),
    "a result is cut off": (
        "results.jsonl", in_last_line(lambda line: line[:8]),
        "JSONDecodeError: Unterminated string starting at: line 1 column 8 (char 7)"),
}

# The same for files whose every line can be read, but whose results are not those of the whole run.
INCOMPLETE = {
    "no results": (
        "results.jsonl", lambda text: "", "ValueError: results.jsonl has 0 result(s), but run.json counts 3"),
    "a result is missing": (
        "results.jsonl", lambda text: "".join(text.splitlines(True)[:-1]),
        "ValueError: results.jsonl has 2 result(s), but run.json counts 3"),
    "a result too many": (
        "results.jsonl", lambda text: text + text.splitlines(True)[-1],
        "ValueError: results.jsonl has 4 result(s), but run.json counts 3"),
    "a score is missing": (
        "results.jsonl", in_last_line(lambda line: with_parts(line, scores={})),
        "ValueError: results.jsonl has no score 'exact_match' for the case 'c'"),
}

# The commands that read a saved run by its folder. GOOD is a whole run, and FILE a file to write.
READERS = pytest.mark.parametrize("command", [
    "report BAD", "compare BAD GOOD --fail-on-regression", "compare GOOD BAD", "compare GOOD BAD -o FILE"])


def check_refused(capsys, tmp_path, command, bad, reason):
    """``command`` ends with exit code 2 and one line that names the folder ``bad``, and writes no report."""
    capsys.readouterr()
    paths = {"BAD": bad, "GOOD": saved_run(tmp_path, "good"), "FILE": tmp_path / "report.md"}
    assert main([str(paths.get(word, word)) for word in command.split()]) == 2
    assert capsys.readouterr() == ("", f"evalkit: error: {bad} is not a saved evalkit run ({reason})\n")
    assert not paths["FILE"].exists()


@READERS
@pytest.mark.parametrize("file, edit, reason", [*UNREADABLE.values(), *INCOMPLETE.values()],
                         ids=[*UNREADABLE, *INCOMPLETE])
def test_compare_and_report_name_the_folder_that_is_no_saved_run(tmp_path, capsys, command, file, edit, reason):
    bad = saved_run(tmp_path, "bad")
    change(bad, file, edit)
    check_refused(capsys, tmp_path, command, bad, reason)


@READERS
def test_compare_and_report_name_a_folder_without_a_run(tmp_path, capsys, command):
    (tmp_path / "empty").mkdir()
    saved_run(tmp_path / "runs", "a-run")
    for name in ("nowhere", "empty", "runs"):
        check_refused(capsys, tmp_path, command, tmp_path / name, "missing run.json")


@READERS
def test_compare_and_report_refuse_a_file_in_place_of_a_folder(tmp_path, capsys, command):
    file = saved_run(tmp_path, "bad") / "run.json"
    check_refused(capsys, tmp_path, command, file,
                  f"NotADirectoryError: [Errno 20] Not a directory: '{file / 'run.json'}'")


@READERS
@pytest.mark.parametrize("closed", ["run.json", "."])
def test_compare_and_report_refuse_a_run_that_they_cannot_open(tmp_path, capsys, command, closed):
    bad = saved_run(tmp_path, "bad")
    (bad / closed).chmod(0)
    try:
        if os.access(bad / closed, os.R_OK):
            pytest.skip("this user can read a file without read permission, as root can")
        check_refused(capsys, tmp_path, command, bad,
                      f"PermissionError: [Errno 13] Permission denied: '{bad / 'run.json'}'")
    finally:
        (bad / closed).chmod(0o700)


def check_stopped(capsys, tmp_path, saved, line, *flags):
    """``evalkit run`` ends with exit code 2 and ``line`` before any task, and makes no folder. ``saved`` is the
    only run there is, one of the second eval."""
    assert run_two_evals(tmp_path, GOOD_SECOND, *flags) == 2
    assert capsys.readouterr() == ("", f"evalkit: error: {line}\n")
    assert not (tmp_path / "task-ran").exists()
    assert [*(tmp_path / "runs").iterdir()] == [saved.parent] and [*saved.parent.iterdir()] == [saved]


@pytest.mark.parametrize("file, edit, reason", INCOMPLETE.values(), ids=INCOMPLETE)
def test_a_baseline_with_incomplete_results_exits_2_before_any_task(tmp_path, capsys, file, edit, reason):
    saved = saved_run(tmp_path / "runs" / "second", "bad")
    change(saved, file, edit)
    problem = f"{saved} is not a saved evalkit run ({reason})"
    check_stopped(capsys, tmp_path, saved, f"Eval 'second': {problem}", "--fail-on-regression")
    check_stopped(capsys, tmp_path, saved, f"Eval 'first': {problem}", "--baseline", str(saved))


# What is wrong with the run.json of the newest run, and the reason that evalkit gives.
DAMAGED = {
    "cut off": (lambda text: text[:16], "JSONDecodeError: Unterminated string starting at: line 2 column 13 (char 14)"),
    "empty": (lambda text: "", "JSONDecodeError: Expecting value: line 1 column 1 (char 0)"),
    "not UTF-8": (lambda text: "\xff", "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 0: "
                                       "invalid start byte"),
    "a list": (lambda text: "[]", "AttributeError: 'list' object has no attribute 'get'"),
    "the config is null": (lambda text: with_parts(text, config=None),
                           "AttributeError: 'NoneType' object has no attribute 'get'"),
    "the summary is null": (lambda text: with_parts(text, summary=None),
                            "AttributeError: 'NoneType' object has no attribute 'values'"),
    "a word as max_error_rate": (lambda text: with_parts(text, config={"max_error_rate": "low"}),
                                 "TypeError: '<=' not supported between instances of 'float' and 'str'"),
}


@pytest.mark.parametrize("edit, reason", DAMAGED.values(), ids=DAMAGED)
def test_a_damaged_run_json_stops_the_search_for_the_baseline_and_is_named(tmp_path, capsys, edit, reason):
    saved = saved_run(tmp_path / "runs" / "second", "bad")
    change(saved, "run.json", edit)
    check_stopped(capsys, tmp_path, saved, f"Eval 'second': can't read {saved / 'run.json'} ({reason})")


def test_a_run_json_without_read_permission_stops_the_search_for_the_baseline(tmp_path, capsys):
    saved = saved_run(tmp_path / "runs" / "second", "bad")
    file = saved / "run.json"
    file.chmod(0)
    try:
        if os.access(file, os.R_OK):
            pytest.skip("this user can read a file without read permission, as root can")
        check_stopped(capsys, tmp_path, saved, f"Eval 'second': can't read {file} "
                                               f"(PermissionError: [Errno 13] Permission denied: '{file}')")
    finally:
        file.chmod(0o600)


def test_a_damaged_run_json_counts_only_while_no_newer_run_can_be_the_baseline(tmp_path, capsys):
    home = tmp_path / "runs" / "second"
    change(saved_run(home, "1-damaged"), "run.json", lambda text: "")
    good = saved_run(home, "2-good")
    change(saved_run(home, "3-no-cases"), "run.json", lambda text: "{}")
    assert run_two_evals(tmp_path, GOOD_SECOND) == 0
    out, err = capsys.readouterr()
    assert err == "" and "vs 2-good: 0 improved, 0 regressed" in out
    change(saved_run(home, "4-damaged"), "run.json", lambda text: "")
    for flags in (["--no-baseline"], ["--baseline", str(good)]):
        assert run_two_evals(tmp_path, GOOD_SECOND, *flags) == 0
        assert capsys.readouterr().err == ""


@pytest.mark.parametrize("file, edit, reason", INCOMPLETE.values(), ids=INCOMPLETE)
def test_load_raises_a_plain_value_error_for_incomplete_results(tmp_path, file, edit, reason):
    saved = saved_run(tmp_path, "bad")
    change(saved, file, edit)
    with pytest.raises(ValueError) as exc:
        RunResult.load(saved)
    assert type(exc.value) is ValueError and f"ValueError: {exc.value}" == reason


def test_load_names_a_score_that_only_the_first_result_lacks(tmp_path):
    def without_the_second_score(text):
        first, *others = text.splitlines()
        row = json.loads(first)
        del row["scores"]["regex_match"]
        return "\n".join([json.dumps(row), *others]) + "\n"

    cases = Dataset([Example(id=c, input="x", expected="x") for c in "abc"])
    saved = Runner(str, [ExactMatch(), RegexMatch("x")]).run(cases).save(tmp_path)
    change(saved, "results.jsonl", without_the_second_score)
    with pytest.raises(ValueError) as exc:
        RunResult.load(saved)
    assert str(exc.value) == "results.jsonl has no score 'regex_match' for the case 'a'"


def test_load_raises_the_error_of_a_part_that_it_cannot_read_first(tmp_path):
    saved = saved_run(tmp_path, "bad")
    change(saved, "results.jsonl", lambda text: text[:8])
    with pytest.raises(json.JSONDecodeError) as exc:
        RunResult.load(saved)
    assert exc.value.doc == '{"id": "'
    change(saved, "results.jsonl", lambda text: "")
    change(saved, "run.json", lambda text: without_part(text, "duration_s"))
    with pytest.raises(KeyError, match="duration_s"):
        RunResult.load(saved)


@pytest.mark.parametrize("file, edit", [
    ("results.jsonl", lambda text: text.replace("\n", "\n\n")),
    ("run.json", lambda text: without_part(text, "summary")),
    ("run.json", lambda text: with_parts(text, summary=None)),
    ("run.json", lambda text: with_parts(text, summary={"exact_match": {}})),
], ids=["empty lines", "no summary", "the summary is null", "the summary has no n"])
def test_empty_lines_and_a_run_without_a_summary_still_load(tmp_path, capsys, file, edit):
    saved = saved_run(tmp_path, "whole")
    assert main(["report", str(saved)]) == 0
    before = capsys.readouterr()
    change(saved, file, edit)
    assert main(["report", str(saved)]) == 0
    assert capsys.readouterr() == before


def test_a_run_of_no_cases_and_one_with_trials_and_errors_still_load(tmp_path):
    def task(text):
        return text + 1 if text == "task error" else text  # a TypeError

    cases = Dataset([Example(id="good", input="x", expected="x"), Example(id="task error", input="task error"),
                     Example(id="scorer error", input="x")])
    for dataset, n_results, n_errors in ((Dataset([]), 0, 0), (cases, 9, 6)):
        run = Runner(task, [ExactMatch()], trials=3).run(dataset)
        loaded = RunResult.load(run.save(tmp_path))
        assert (len(loaded), len(loaded.errored_cases)) == (n_results, n_errors)
        assert loaded.summary() == run.summary()


# ---- numbers shown side by side ------------------------------------------

# From the first run to the second, 3 cases improve and 1 regresses. A wrong answer scores 0.5, so a run's mean is
# never its pass rate. With 3 trials its pass rate, pass@k and pass^k are equal; tests/test_trials.py keeps those apart.
UNEVEN = Dataset([Example(id=f"c{i}", input=f"c{i}", expected="right", tags=["x" if i < 3 else "y"])
                  for i in range(6)])
FIRST_RIGHT, SECOND_RIGHT = "c0 c1", "c0 c2 c3 c4"
ONE_AND_THREE_TRIALS = pytest.mark.parametrize("trials", [1, 3])


@scorer(blocking=False)
def close(example, output):
    return 1.0 if output == example.expected else 0.5


def uneven_run(right, trials):
    return Runner(lambda x: "right" if x in right.split() else "wrong", close, trials=trials).run(UNEVEN)


def rows(text, *starts):
    return [line for line in text.splitlines() if line.startswith(starts)]


def uneven_comparison(trials):
    return render_comparison(compare_runs(uneven_run(FIRST_RIGHT, trials), uneven_run(SECOND_RIGHT, trials)))


@ONE_AND_THREE_TRIALS
def test_the_mixed_headline_does_not_swap_improved_and_regressed(trials):
    assert uneven_comparison(trials).splitlines()[2] == (
        "**Mixed.** 3 case(s) improved and 1 regressed. Review the regressions before shipping.")


@pytest.mark.parametrize("trials, row", [
    (1, "close  |  83.3% |  66.7% |    4/6    | 0"),
    (3, "close        |  83.3% |  66.7% |  66.7% |  66.7% |   12/18   | 0"),
])
def test_the_summary_shows_the_mean_then_the_pass_rate(trials, row):
    assert rows(uneven_run(SECOND_RIGHT, trials).format_summary(), "close ") == [row]


@pytest.mark.parametrize("trials, row", [
    (1, "| close | 66.7% | 83.3% | 4/6 | 0 |"),
    (3, "| close | 66.7% | 66.7% | 66.7% | 83.3% | 12/18 | 0 |"),
])
def test_the_report_shows_the_pass_rate_and_the_mean_in_their_own_columns(trials, row):
    assert rows(render_run(uneven_run(SECOND_RIGHT, trials)), "| close |") == [row]


@ONE_AND_THREE_TRIALS
def test_the_tag_table_shows_pass_rates(trials):
    assert rows(render_run(uneven_run(SECOND_RIGHT, trials)), "| x |", "| y |") == [
        f"| x | {3 * trials} | 66.7% |", f"| y | {3 * trials} | 66.7% |"]


@pytest.mark.parametrize("trials, row", [
    (1, "| close | 33.3% | 66.7% | +33.3 | 1 | 3 |"),
    (3, "| close | 33.3% | 66.7% | +33.3 | 33.3% | 66.7% | 33.3% | 66.7% | 1 | 3 |"),
])
def test_the_comparison_shows_the_pass_rate_of_both_runs(trials, row):
    assert rows(uneven_comparison(trials), "| close |") == [row]


@ONE_AND_THREE_TRIALS
def test_the_comparison_shows_the_change_in_the_pass_rate_of_each_tag(trials):
    assert rows(uneven_comparison(trials), "| x |", "| y |") == [
        f"| x | {3 * trials} | 66.7% (0.0) |", f"| y | {3 * trials} | 66.7% (+66.7) |"]


# The task reads RIGHT, not the top of the file: evalkit loads a spec file once per process.
UNEVEN_SPEC = '''
import os
from evalkit import Eval
from test_compare_cli import UNEVEN, close

def task(x):
    return "right" if x in os.environ["RIGHT"].split() else "wrong"

uneven = Eval(name="uneven", dataset=UNEVEN, task=task, scorers=[close])
'''


@pytest.fixture
def uneven_spec(tmp_path, monkeypatch):
    path = tmp_path / "uneven.py"
    path.write_text(UNEVEN_SPEC)
    monkeypatch.chdir(tmp_path)
    return str(path)


def test_the_terminal_shows_the_change_in_the_pass_rate(uneven_spec, monkeypatch, capsys):
    monkeypatch.setenv("RIGHT", FIRST_RIGHT)
    assert main(["run", uneven_spec, "-q"]) == 0
    monkeypatch.setenv("RIGHT", SECOND_RIGHT)
    capsys.readouterr()
    assert main(["run", uneven_spec, "-q"]) == 0
    out = capsys.readouterr().out.splitlines()
    (at,) = [i for i, line in enumerate(out) if line.startswith("vs ")]
    assert out[at].endswith(": 3 improved, 1 regressed") and out[at + 1] == "  close: +33.3 pts"


@pytest.mark.parametrize("key, code, fail_line", [
    ("close", 1, "FAIL uneven: close: pass rate 66.7% is below the threshold 75.0%\n"),
    ("close:pass_rate", 1, "FAIL uneven: close: pass rate 66.7% is below the threshold 75.0%\n"),
    ("close:mean", 0, ""),
])
def test_a_threshold_checks_the_pass_rate_unless_it_names_the_mean(uneven_spec, monkeypatch, capsys,
                                                                   key, code, fail_line):
    # The mean is 83.3%, so a pass-rate threshold that checked it would let this run through.
    monkeypatch.setenv("RIGHT", SECOND_RIGHT)
    assert main(["run", uneven_spec, "-q", "--fail-under", f"{key}=0.75"]) == code
    assert capsys.readouterr().err == fail_line
