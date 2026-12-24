"""The exercises' check accepts each solution, and says what is wrong with an unfinished or wrong answer."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["clock", "packing", "blurbs"]


@pytest.fixture
def exercises(tmp_path):
    """A copy of exercises/, so that a test can change an answer. check.py checks the folder it is in."""
    return shutil.copytree(ROOT / "exercises", tmp_path / "my exercises",
                           ignore=shutil.ignore_patterns("__pycache__"))


def check(folder: Path, *args: str, python_options: tuple[str, ...] = (), **env: str):
    """Run check.py from the folder above the exercises, and return its exit code and the lines it prints."""
    done = subprocess.run([sys.executable, *python_options, str(folder / "check.py"), *args], cwd=folder.parent,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src"), **env},
                          capture_output=True, text=True, encoding="utf-8")
    assert done.stderr == ""
    assert "Traceback" not in done.stdout
    return done.returncode, done.stdout.splitlines()


def quoted_answer(folder: Path, name: str) -> str:
    return shlex.quote(str(folder / name / "answer.py"))


# ---- every exercise --------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_a_solution_passes(exercises, name):
    code, lines = check(exercises, name, "--solution")
    assert code == 0
    assert len(lines) == 1 and lines[0].startswith(f"{name}: right. ")


@pytest.mark.parametrize("name", NAMES)
def test_a_starter_fails_with_a_message(exercises, name):
    code, lines = check(exercises, name)
    assert code == 1
    assert lines and all(line.startswith(f"{name}: ") for line in lines)


@pytest.mark.parametrize("name", NAMES)
def test_a_check_leaves_no_files_behind(exercises, name):
    before = sorted(exercises.parent.rglob("*"))
    check(exercises, name, "--solution")
    assert sorted(exercises.parent.rglob("*")) == before


def test_an_unknown_name_is_a_usage_error():
    done = subprocess.run([sys.executable, str(ROOT / "exercises" / "check.py"), "clocks"],
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True)
    assert done.returncode == 2
    assert done.stdout == ""
    assert "invalid choice: 'clocks'" in done.stderr
    assert "Traceback" not in done.stderr


def test_a_missing_evalkit_is_a_setup_error_that_says_how_to_install_it(exercises):
    # -S leaves out site-packages, where evalkit is installed.
    code, lines = check(exercises, "clock", python_options=("-S",), PYTHONPATH="")
    assert code == 2
    assert lines == ["evalkit is not installed for this Python. See docs/guide.md#install"]


# ---- clock -----------------------------------------------------------------

CASES = {"morning": ("seven am", "07:00"), "evening": ("half past six pm", "18:30"),
         "midnight": ("midnight", "00:00")}


def clock_answer(folder: Path, cases: dict = CASES, scorer: str = "ExactMatch()", options: str = "",
                 thresholds: str = "{'exact_match': 1.0}", top: str = "", bottom: str = "") -> None:
    examples = ", ".join(f"Example({id!r}, {spoken!r}, {time!r})" for id, (spoken, time) in cases.items())
    (folder / "clock" / "answer.py").write_text(f"""\
from clocks import clock
from evalkit import Contains, Dataset, Eval, ExactMatch, Example
{top}
answer = Eval("clock", Dataset([{examples}]), clock, [{scorer}], thresholds={thresholds}{options})
{bottom}
""", encoding="utf-8")


def test_clock_accepts_an_eval_that_catches_every_bad_version(exercises):
    clock_answer(exercises)
    assert check(exercises, "clock") == (
        0, ["clock: right. The eval passes good, and catches chatty, morning_only and no_midnight."])


def test_clock_names_the_versions_that_no_case_shows(exercises):
    clock_answer(exercises, cases={"morning": CASES["morning"]})
    unseen = "No score shows the fault: exact_match passed 1 of 1."
    assert check(exercises, "clock") == (1, [
        f"clock: morning_only got through: evalkit run exits 0, expected 1. It takes pm for am. {unseen}",
        f"clock: no_midnight got through: evalkit run exits 0, expected 1. It crashes on midnight. {unseen}"])


def test_clock_names_the_version_that_a_loose_scorer_lets_through(exercises):
    clock_answer(exercises, scorer="Contains()", thresholds="{'contains': 1.0}")
    assert check(exercises, "clock") == (1, [
        "clock: chatty got through: evalkit run exits 0, expected 1. It answers in a sentence, not with the time "
        "alone. No score shows the fault: contains passed 3 of 3."])


def test_clock_says_when_a_scorer_failed_but_the_eval_did_not(exercises):
    clock_answer(exercises, thresholds="{}")
    code, lines = check(exercises, "clock")
    assert code == 1
    assert lines == [
        "clock: chatty got through: evalkit run exits 0, expected 1. It answers in a sentence, not with the time "
        "alone. The scores show the fault, but the eval accepts them: exact_match passed 0 of 3.",
        "clock: morning_only got through: evalkit run exits 0, expected 1. It takes pm for am. "
        "The scores show the fault, but the eval accepts them: exact_match passed 2 of 3."]


def test_clock_says_when_the_eval_fails_the_good_version(exercises):
    clock_answer(exercises, cases={**CASES, "evening": ("half past six pm", "18:00")})
    assert check(exercises, "clock") == (1, [
        "clock: good fails: evalkit run exits 1, expected 0. good makes no mistakes, so look for one in the eval. "
        "evalkit says: exact_match: pass rate 66.7% is below the threshold 100.0%"])


def test_the_good_clock_knows_every_kind_of_time_that_its_file_names(exercises):
    clock_answer(exercises, cases={**CASES, "noon": ("noon", "12:00"), "after-midnight": ("twelve am", "00:00"),
                                   "after-noon": ("quarter past twelve pm", "12:15"),
                                   "day-before": ("quarter to twelve am", "23:45")})
    assert check(exercises, "clock")[0] == 0


def test_the_clock_says_which_time_it_does_not_understand(exercises):
    clock_answer(exercises, cases={**CASES, "evening": ("nine o'clock", "21:00")})
    code, lines = check(exercises, "clock")
    assert code == 1
    assert "ValueError: this clock does not understand \"nine o'clock\"" in lines[0]


@pytest.mark.parametrize("broken", [
    {"top": "def broken("},
    {"options": ", treshold=1.0"},
    {"options": ", runner_options={'concurency': 2}"},
    {"options": ", runner_options={'concurrency': 0}"},
    {"top": "raise SystemExit(1)"},
    {"top": "raise SystemExit(0)"},
    {"bottom": "second = Eval('b', answer.dataset, clock, [ExactMatch()], runner_options={'concurency': 2})"},
    {"bottom": "second = Eval('b', answer.dataset, clock, [ExactMatch()], runner_options={'concurrency': 0})"},
], ids=["syntax-error", "misspelled-argument", "misspelled-option", "bad-value", "exits-1", "exits-0",
        "second-eval-misspelled-option", "second-eval-bad-value"])
def test_a_broken_file_is_not_a_caught_version(exercises, broken):
    clock_answer(exercises, **broken)
    code, lines = check(exercises, "clock")
    assert code == 1
    assert len(lines) == 1 and lines[0].startswith("clock: answer.py does not run: ")
    assert lines[0].endswith(f"To see it yourself: CLOCK=good evalkit run {quoted_answer(exercises, 'clock')}")


def test_a_syntax_error_is_named(exercises):
    clock_answer(exercises, top="def broken(")
    assert "SyntaxError: '(' was never closed" in check(exercises, "clock")[1][0]


def test_an_error_that_ends_in_a_question_mark_gets_no_full_stop(exercises):
    clock_answer(exercises, top="raise SystemExit('Did you mean noon?')")
    code, lines = check(exercises, "clock")
    assert code == 1
    assert len(lines) == 1 and lines[0].startswith("clock: answer.py does not run: ")
    assert lines[0].endswith("Did you mean noon? To see it yourself: CLOCK=good evalkit run "
                             + quoted_answer(exercises, "clock"))


def test_an_error_does_not_repeat_the_path_of_the_answer(exercises):
    clock_answer(exercises, top="1 / 0")
    message = check(exercises, "clock")[1][0].partition(" To see it yourself: ")[0]
    # evalkit names the line for some errors only.
    assert message.replace("line 3: ", "") == (
        "clock: answer.py does not run: ZeroDivisionError: division by zero.")


def test_a_file_that_breaks_with_one_version_has_not_caught_it(exercises):
    clock_answer(exercises, top="clock('midnight')")
    code, lines = check(exercises, "clock")
    assert code == 1
    assert len(lines) == 1 and lines[0].startswith("clock: answer.py does not run with no_midnight: ")


# ---- packing ---------------------------------------------------------------

FULL = 'packing: output "Water, a map and a coat.", needed water, map, coat: '
MAPLE = 'packing: output "Water and maple syrup.", needed water, map, coat: '
TENT = 'packing: output "a tent", needed tent, rope: '
NO_EXPECTED = 'packing: output "a tent", with expected=None: '
EMPTY = 'packing: output "a tent", with expected=[]: '

RIGHT_SCORER = """\
@scorer
def packed(example, output):
    if not example.expected:
        raise ValueError("no needed things")
    words = re.findall("[a-z]+", output.lower())
    missing = [thing for thing in example.expected if thing not in words]
    return 1 - len(missing) / len(example.expected), "missing: " + ", ".join(missing)
"""


def packing_answer(folder: Path, scorer: str, scorers: str = "packed") -> None:
    (folder / "packing" / "answer.py").write_text(f"""\
import re
from evalkit import Eval, Score, scorer
from trips import TRIPS, pack

{scorer}
answer = Eval("packing", TRIPS, pack, [{scorers}])
""", encoding="utf-8")


def change(old: str, new: str) -> str:
    assert old in RIGHT_SCORER
    return RIGHT_SCORER.replace(old, new)


def test_packing_accepts_a_scorer_function(exercises):
    packing_answer(exercises, RIGHT_SCORER)
    assert check(exercises, "packing") == (0, ["packing: right. The scorer is right about all 5 outputs."])


def test_packing_accepts_a_reason_in_capital_letters(exercises):
    packing_answer(exercises, change('", ".join(missing)', '", ".join(missing).upper()'))
    assert check(exercises, "packing")[0] == 0


def test_packing_accepts_a_scorer_class(exercises):
    packing_answer(exercises, """\
class Packed:
    name = "packed"

    def score(self, example, output):
        found = [thing for thing in example.expected if re.search(rf"\\b{thing}\\b", output, re.I)]
        missing = set(example.expected) - set(found)
        return Score(self.name, len(found) / len(example.expected), passed=not missing, reason=f"no {missing}")
""", scorers="Packed()")
    assert check(exercises, "packing")[0] == 0


@pytest.mark.parametrize("scorer, problems", [
    (change('re.findall("[a-z]+", output.lower())', "output.lower()"), [
        MAPLE + 'the value is 0.67, expected 0.33. Only the water is there: "maple" is not a map.']),
    (change("1 - len(missing) / len(example.expected)", "not missing"), [
        MAPLE + 'the value is 0.00, expected 0.33. Only the water is there: "maple" is not a map.',
        TENT + "the value is 0.00, expected 0.50. One of the two things is there."]),
    (change('"[a-z]+", output.lower()', '"[A-Za-z]+", output'), [
        FULL + "the value is 0.67, expected 1.00. All three are there: capital letters and commas do not matter.",
        MAPLE + 'the value is 0.00, expected 0.33. Only the water is there: "maple" is not a map.']),
    (change('"missing: " + ", ".join(missing)', '""'), [
        MAPLE + 'the reason is "", expected it to name map, coat.',
        TENT + 'the reason is "", expected it to name rope.']),
    (change('", ".join(missing)', '", ".join(missing[:1])'), [
        MAPLE + 'the reason is "missing: map", expected it to name map, coat.']),
    (change('"missing: " + ", ".join(missing)', '"needed: " + ", ".join(example.expected)'), [
        MAPLE + 'the reason is "needed: water, map, coat", the same as when nothing is missing.']),
    (change('raise ValueError("no needed things")', 'return 1.0, ""'), [
        NO_EXPECTED + "the value is 1.00, expected an error. A trip without needed things is a mistake in the data.",
        EMPTY + "the value is 1.00, expected an error. A trip without needed things is a mistake in the data."]),
    (change('return 1 - len(missing) / len(example.expected), "missing: " + ", ".join(missing)',
            'return Score("packed", 1 - len(missing) / len(example.expected), True, f"missing: {missing}")'), [
        MAPLE + "it passes, expected a fail, because map, coat are missing.",
        TENT + "it passes, expected a fail, because rope is missing."]),
    (change('return 1 - len(missing) / len(example.expected), "missing: " + ", ".join(missing)',
            'return Score("packed", 1 - len(missing) / len(example.expected), False, f"missing: {missing}")'), [
        FULL + "it fails, expected a pass, because nothing is missing."]),
    (change("    words =", "    output.index('a map')\n    words ="), [
        MAPLE + "the scorer crashes: ValueError: substring not found",
        TENT + "the scorer crashes: ValueError: substring not found"]),
], ids=["parts-of-words", "only-0-or-1", "minds-case", "empty-reason", "names-one-missing-thing",
        "names-everything-needed", "passes-without-needed-things", "passes-with-something-missing",
        "fails-with-nothing-missing", "crashes"])
def test_packing_says_which_output_the_scorer_got_wrong(exercises, scorer, problems):
    packing_answer(exercises, scorer)
    assert check(exercises, "packing") == (1, problems)


def test_packing_says_that_a_broken_file_does_not_run(exercises):
    packing_answer(exercises, "def broken(")
    code, lines = check(exercises, "packing")
    assert code == 1
    assert len(lines) == 1 and lines[0].startswith("packing: answer.py does not run: ")
    assert lines[0].endswith(f"To see it yourself: evalkit run {quoted_answer(exercises, 'packing')}")


def test_packing_checks_one_scorer(exercises):
    packing_answer(exercises, RIGHT_SCORER, scorers="packed, scorer(lambda example, output: True, name='other')")
    assert check(exercises, "packing") == (1, [
        "packing: answer.py has 2 scorers in its Eval, expected only the one you wrote."])


# ---- blurbs ----------------------------------------------------------------

def blurbs_answer(folder: Path, trials: int, thresholds: str, scorer: str = "keeps_the_secret",
                  top: str = "") -> None:
    (folder / "blurbs" / "answer.py").write_text(f"""\
from evalkit import Contains, Eval
from films import FILMS, keeps_the_secret, write
{top}
answer = Eval("blurbs", FILMS, write, [{scorer}], trials={trials}, thresholds={thresholds})
""", encoding="utf-8")


@pytest.mark.parametrize("trials, thresholds", [
    (5, "{'keeps_the_secret:pass^k': 1.0}"),
    (5, "{'keeps_the_secret': 1.0}"),
], ids=["every-trial-of-every-case", "all-trials"])
def test_blurbs_accepts_enough_trials_with_a_threshold_that_allows_no_slip(exercises, trials, thresholds):
    blurbs_answer(exercises, trials, thresholds)
    assert check(exercises, "blurbs") == (0, ["blurbs: right. The eval passes careful, and catches careless."])


CARELESS = ("blurbs: careless got through: evalkit run exits 0, expected 1. Now and then it gives away the ending of "
            "one film. ")


@pytest.mark.parametrize("trials, thresholds, why", [
    (1, "{'keeps_the_secret:pass^k': 1.0}",
     "No score shows the fault: keeps_the_secret passed 4 of 4."),
    (3, "{'keeps_the_secret:pass^k': 1.0}",
     "No score shows the fault: keeps_the_secret passed 12 of 12."),
    (5, "{'keeps_the_secret': 0.9}",
     "The scores show the fault, but the eval accepts them: keeps_the_secret passed 19 of 20."),
    (5, "{'keeps_the_secret:pass@k': 1.0}",
     "The scores show the fault, but the eval accepts them: keeps_the_secret passed 19 of 20."),
], ids=["one-trial", "three-trials", "pass-rate-90", "pass-at-k"])
def test_blurbs_says_why_careless_got_through(exercises, trials, thresholds, why):
    blurbs_answer(exercises, trials, thresholds)
    assert check(exercises, "blurbs") == (1, [CARELESS + why])


def test_blurbs_says_when_the_eval_fails_the_careful_writer(exercises):
    blurbs_answer(exercises, 5, "{'contains': 1.0}", scorer="Contains()")
    assert check(exercises, "blurbs") == (1, [
        "blurbs: careful fails: evalkit run exits 1, expected 0. careful makes no mistakes, so look for one in the "
        "eval. evalkit says: contains: pass rate 0.0% is below the threshold 100.0%"])


def test_blurbs_says_that_a_broken_file_does_not_run(exercises):
    blurbs_answer(exercises, 5, "{}", top="def broken(")
    code, lines = check(exercises, "blurbs")
    assert code == 1
    assert len(lines) == 1 and lines[0].startswith("blurbs: answer.py does not run: ")
    assert lines[0].endswith(f"To see it yourself: WRITER=careful evalkit run {quoted_answer(exercises, 'blurbs')}")
