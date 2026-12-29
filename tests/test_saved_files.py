"""The files of a saved run: what is in them, and how evalkit writes and replaces them."""
import json
import os
import re
from datetime import date

import pytest

from evalkit import Dataset, ExactMatch, Example, Runner, RunResult, Score, render_run, scorer
from evalkit.cli import main

EVAL_FILE = """
from evalkit import Eval, ExactMatch
from test_saved_files import CASES, answer, half
letters = Eval("letters", CASES, answer, [ExactMatch(), half], trials=2, max_error_rate=0.6,
               run_facts={"prompt": "p1", "judge": "small"}, match_facts=["judge"], thresholds={"half:mean": 0.2})
"""

CASES = Dataset([Example("right", "x", "x", {"level": 1}, ["quick", "easy"]), Example("fails", "boom", tags=["quick"]),
                 Example("dated", "day", {"day": 1}, tags=["quick"]), Example("left-out", "y")], name="abc")


async def answer(text):
    if text == "boom":
        raise ValueError("no answer")
    return {"day": date(2026, 1, 2)} if text == "day" else text


@scorer(blocking=False)
def half(example, output):
    return Score("half", 0.5, reason="half\nright", metadata={"day": date(2026, 1, 2)})


# Only what differs from run to run is left out: the id, the times and the durations.
CONFIG_OF_THE_RUNNER = """\
    "task": "letters",
    "scorers": [
      "exact_match",
      "half"
    ],
    "concurrency": 8,
    "timeout_s": null,
    "retries": 0,
    "trials": 2,
    "case_threshold": 0.5,
    "required": [],
    "weights": {
      "exact_match": 1.0,
      "half": 1.0
    }"""
CONFIG_OF_THE_COMMAND = """,
    "eval": "letters",
    "run_facts": {
      "prompt": "p1",
      "judge": "small"
    },
    "match_facts": [
      "judge"
    ],
    "selection": {
      "tags": [
        "quick"
      ],
      "match": "any"
    },
    "max_error_rate": 0.6,
    "thresholds": {
      "half:mean": 0.2,
      "exact_match": 0.3
    }"""
RUN_JSON = """\
{
  "run_id": "ID",
  "started_at": "TIME",
  "duration_s": 0.0,
  "dataset": {
    "name": "abc",
    "fingerprint": "FINGERPRINT"
  },
  "config": {
CONFIG
  },
  "summary": {
    "exact_match": {
      "name": "exact_match",
      "n": 6,
      "mean": 0.3333333333333333,
      "pass_rate": 0.3333333333333333,
      "n_passed": 2,
      "n_scorer_errors": 0
    },
    "half": {
      "name": "half",
      "n": 6,
      "mean": 0.3333333333333333,
      "pass_rate": 0.0,
      "n_passed": 0,
      "n_scorer_errors": 0
    }
  },
  "latency": {
    "mean": 0.0,
    "p50": 0.0,
    "p95": 0.0,
    "max": 0.0
  },
  "case_pass_rate": 0.333333,
  "n_task_errors": 2,
  "n_errored_cases": 2,
  "error_rate": 0.333333
}"""
HALF = ('"half": {"name": "half", "value": 0.5, "passed": false, "reason": "half\\nright", '
        '"metadata": {"day": "2026-01-02"}}')
FAILED = '"value": 0.0, "passed": false, "reason": "task failed: ValueError: no answer", ' \
         '"error": "task failed: ValueError: no answer"}'
ROWS = [
    '{"id": "right", "trial": N, "input": "x", "expected": "x", "metadata": {"level": 1}, "tags": ["easy", "quick"], '
    '"output": "x", "error": null, "latency_s": 0.0, "attempts": 1, "case_score": 0.75, "case_passed": true, "scores": '
    '{"exact_match": {"name": "exact_match", "value": 1.0, "passed": true, "reason": ""}, ' + HALF + '}}',
    '{"id": "fails", "trial": N, "input": "boom", "expected": null, "metadata": {}, "tags": ["quick"], '
    '"output": null, "error": "ValueError: no answer", "latency_s": 0.0, "attempts": 1, "case_score": 0.0, '
    '"case_passed": false, "scores": {"exact_match": {"name": "exact_match", ' + FAILED + ', "half": {"name": "half", '
    + FAILED + '}}',
    '{"id": "dated", "trial": N, "input": "day", "expected": {"day": 1}, "metadata": {}, "tags": ["quick"], '
    '"output": {"day": "2026-01-02"}, "error": null, "latency_s": 0.0, "attempts": 1, "case_score": 0.25, '
    '"case_passed": false, "scores": {"exact_match": {"name": "exact_match", "value": 0.0, "passed": false, "reason": '
    '"expected {\'day\': 1}, got {\'day\': datetime.date(2026, 1, 2)}"}, ' + HALF + '}}',
]
RESULTS = "".join(row.replace('"trial": N', f'"trial": {n}') + "\n" for row in ROWS for n in (1, 2))


def steady(text):
    """The text of a saved file without the parts that differ from run to run."""
    text = re.sub(r'("run_id": )"\d{8}T\d{6}\.\d{3}Z-[0-9a-f]{6}"', r'\1"ID"', text)
    text = re.sub(r'("started_at": )"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00"', r'\1"TIME"', text)
    text = re.sub(r'(?m)^(    "(?:mean|p50|p95|max)"|  "duration_s"): [\d.e-]+', r"\1: 0.0", text)
    return re.sub(r'("latency_s"): [\d.e-]+', r"\1: 0.0", text)


def check_files(run_dir, config):
    fingerprint = "5f446d1086f5dd87db06a8f7751fb8ac455db9a802327114b8d6bfc3176ad69d"
    assert steady((run_dir / "run.json").read_text()) == (
        RUN_JSON.replace("CONFIG", config).replace("FINGERPRINT", fingerprint))
    assert steady((run_dir / "results.jsonl").read_text()) == RESULTS


def test_evalkit_run_saves_these_files(tmp_path):
    (tmp_path / "evals.py").write_text(EVAL_FILE)
    assert main(["run", str(tmp_path / "evals.py"), "--tag", "quick", "--fail-under", "exact_match=0.3", "-q",
                 "-o", str(tmp_path / "runs")]) == 0
    [run_dir] = (tmp_path / "runs" / "letters").iterdir()
    assert sorted(file.name for file in run_dir.iterdir()) == ["report.md", "results.jsonl", "run.json"]
    check_files(run_dir, CONFIG_OF_THE_RUNNER + CONFIG_OF_THE_COMMAND)


def test_save_in_python_saves_these_files(tmp_path):
    run = Runner(answer, [ExactMatch(), half], trials=2, name="letters").run(CASES.tagged("quick"))
    run_dir = run.save(tmp_path)
    assert run_dir == tmp_path / run.run_id
    assert sorted(file.name for file in run_dir.iterdir()) == ["results.jsonl", "run.json"]
    check_files(run_dir, CONFIG_OF_THE_RUNNER)


# ---- values that JSON refuses ----------------------------------------------

class NoStr:
    def __str__(self):
        raise RuntimeError("no text")

    def __repr__(self):
        return "NoStr()"


class NoText(NoStr):
    __repr__ = NoStr.__str__


def holds_itself():
    value = [1]
    value.append(value)
    return value


def nested(depth):
    value = "x"
    for _ in range(depth):
        value = [value]
    return value


# Each value, and the text that is saved in its place.
REFUSED = {
    "tuple as a key": ({("a", "b"): 1}, "{('a', 'b'): 1}"),
    "holds itself": (holds_itself(), "[1, [...]]"),
    # How deep Python can go depends on the size of the stack: with 16 MB, 3.15 writes 116,000 levels.
    "deep nesting": (nested(1_000_000), "<list that can't be shown as text>"),
    "no str": (NoStr(), "NoStr()"),
    "no text at all": (NoText(), "<NoText that can't be shown as text>"),
    "a list with one": ([1, NoText()], "<list that can't be shown as text>"),
}
# Where a trial can have one: the options of its Example, and what the saved trial then has at that place.
PLACES = {
    "output": lambda row: row["output"],
    "input": lambda row: row["input"],
    "expected": lambda row: row["expected"],
    "metadata": lambda row: row["metadata"]["odd"],
    "scores.graded": lambda row: row["scores"]["graded"]["metadata"]["odd"],
}


def refused_run_parts(value, place):
    """The cases, the task and the scorer of a run in which one trial of two has ``value`` at ``place``."""
    odd = {"input": "in"}
    if place in ("input", "expected"):
        odd[place] = value
    elif place == "metadata":
        odd["metadata"] = {"odd": value, "level": 1}

    def task(ex):
        return value if place == "output" and ex.id == "odd" else "out"

    @scorer(blocking=False)
    def graded(example, output):
        extra = {"odd": value, "level": 1} if place == "scores.graded" and example.id == "odd" else {}
        return Score("graded", 0.75, passed=False, reason="so so", metadata=extra)
    return Dataset([Example("odd", **odd), Example("plain", "in")]), task, [graded]


REFUSED_EVAL = """
from evalkit import Eval
from test_saved_files import REFUSED, refused_run_parts
cases, task, scorers = refused_run_parts(REFUSED[{value!r}][0], {place!r})
odd = Eval("odd", cases, task, scorers, runner_options={{"pass_example": True}})
"""
each_place = pytest.mark.parametrize("place", PLACES)
each_refused = pytest.mark.parametrize("name", REFUSED)


def check_saved_as_text(run_dir, name, place):
    odd, plain = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]
    assert PLACES[place](odd) == REFUSED[name][1]
    assert odd["saved_as_text"] == [place] and "saved_as_text" not in plain
    for part in ("metadata", "scores.graded"):
        if part == place:  # the values beside it stay as they are
            assert (odd["metadata"] if part == "metadata" else odd["scores"]["graded"]["metadata"])["level"] == 1
    loaded = RunResult.load(run_dir)
    assert [r.saved_as_text for r in loaded] == [(place,), ()]
    assert [(r.error, r.scores["graded"].value, r.scores["graded"].reason) for r in loaded] == [(None, 0.75, "so so")] * 2


@each_place
@each_refused
def test_evalkit_run_saves_a_value_that_json_refuses_as_text(tmp_path, capsys, name, place):
    (tmp_path / "evals.py").write_text(REFUSED_EVAL.format(value=name, place=place))
    assert main(["run", str(tmp_path / "evals.py"), "-q", "-o", str(tmp_path / "runs")]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert f"1 trial has a value that can't be written as JSON and was saved as text: {place}" in out.splitlines()
    [run_dir] = (tmp_path / "runs" / "odd").iterdir()
    check_saved_as_text(run_dir, name, place)
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert main(["report", str(run_dir)]) == 0
    assert without_times(capsys.readouterr().out) == without_times(report)


def without_times(report):
    return re.sub(r"\d+\.\d+s", "0s", report)


@each_place
@each_refused
def test_save_saves_a_value_that_json_refuses_as_text(tmp_path, name, place):
    cases, task, scorers = refused_run_parts(REFUSED[name][0], place)
    run = Runner(task, scorers, pass_example=True).run(cases)
    run_dir = run.save(tmp_path)
    check_saved_as_text(run_dir, name, place)
    # The result in memory keeps the value, and its report shows the text all the same.
    assert run.results[0].saved_as_text == ()
    assert without_times(render_run(run)) == without_times(render_run(RunResult.load(run_dir)))
    # Saved once more, the trial is still marked.
    again = RunResult.load(run_dir).save(tmp_path / "again")
    assert (again / "results.jsonl").read_text() == (run_dir / "results.jsonl").read_text()


def test_the_terminal_counts_the_trials_and_names_the_places(tmp_path, capsys):
    (tmp_path / "evals.py").write_text("""
from evalkit import Dataset, Eval, Example, ExactMatch
both = Eval("both", Dataset([Example("a", "x", metadata={(1, 2): 3}), Example("b", "y"), Example("c", "z", "z")]),
            lambda text: {(1, 2): 3} if text != "z" else text, [ExactMatch()], max_error_rate=1)
""")
    assert main(["run", str(tmp_path / "evals.py"), "-q", "-o", str(tmp_path / "runs")]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if "saved as text" in line]
    assert lines == ["2 trials have a value that can't be written as JSON and was saved as text: output, metadata"]
    [run_dir] = (tmp_path / "runs" / "both").iterdir()
    assert dict(RunResult.load(run_dir).results[0].example.metadata) == {"(1, 2)": 3}


@pytest.mark.parametrize("depth", [*range(930, 1000, 5), 9_950, 9_990, 36_000, 45_000, 60_000])
def test_a_run_with_a_nested_output_always_loads(tmp_path, depth):
    """Python writes some values as JSON that it can't read, and how deep it can go depends on the caller."""
    run = Runner(lambda _: nested(depth), refused_run_parts(None, "output")[2]).run(Dataset([Example("a", "x")]))
    assert len(RunResult.load(run.save(tmp_path))) == 1


# ---- the fingerprint -------------------------------------------------------

@each_refused
@pytest.mark.parametrize("place", ["input", "expected", "metadata"])
def test_a_dataset_with_a_value_that_json_refuses_has_a_fingerprint(name, place):
    first, again = (refused_run_parts(REFUSED[name][0], place)[0].fingerprint for _ in range(2))
    assert first == again != refused_run_parts("plain", place)[0].fingerprint


def test_keys_of_several_types_have_a_fingerprint():
    # JSON can write these, but not sort them.
    prints = {Dataset([Example("a", "x", metadata=m)]).fingerprint for m in ({1: "a", "b": 2}, {1: "a", "b": 3})}
    assert len(prints) == 2


def test_the_fingerprint_of_other_datasets_is_the_same_as_ever():
    cases = [Example("a", {"b": [1, 2.5, None], "a": "\u00e9"}, date(2026, 1, 2), {"n": {1: True}}, ["t"]),
             Example("b", ("x", "y"))]
    assert Dataset(cases).fingerprint == "0451f935062da639c84ad64eee709d7ff181ffe86aee74a4cbfc285a4036618c"


# ---- how save() writes the files -------------------------------------------

def test_save_gives_the_files_the_mode_of_any_new_file(tmp_path):
    run = Runner(str, [ExactMatch()]).run(CASES)
    before = os.umask(0o026)
    try:
        run_dir = run.save(tmp_path)
        assert {file.name: oct(file.stat().st_mode & 0o777) for file in run_dir.iterdir()} == {
            "run.json": "0o640", "results.jsonl": "0o640"}
    finally:
        os.umask(before)


def test_a_save_that_fails_leaves_the_old_run_json_and_no_other_file(tmp_path):
    run = Runner(str, [ExactMatch()]).run(CASES)
    run_dir = run.save(tmp_path)
    before = (run_dir / "run.json").read_text()
    run.config[("a", "b")] = 1
    with pytest.raises(TypeError, match="keys must be str"):
        run.save(tmp_path)
    assert (run_dir / "run.json").read_text() == before
    assert sorted(file.name for file in run_dir.iterdir()) == ["results.jsonl", "run.json"]
