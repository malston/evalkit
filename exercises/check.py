"""Check your answer to an exercise: ``python exercises/check.py clock``.

Add ``--solution`` to check the worked solution instead. Exits 0 when the answer is right, 1 when it is not, with
one line for each problem, and 2 when the command or the setup is wrong.

It checks the exercises in the folder it is in, and saves its runs in a temporary folder.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

try:
    from evalkit import Dataset, Example, Runner, Score, load_evals
except ImportError:
    print("evalkit is not installed for this Python. See docs/guide.md#install")
    sys.exit(2)

sys.dont_write_bytecode = True  # so that loading an answer leaves no files behind


@dataclass(frozen=True)
class Run:
    """What ``evalkit run`` did with an answer."""

    exit_code: int
    failed_checks: list[str]  # what evalkit gave as the reason for exit code 1
    passed: list[tuple[str, int, int]]  # for each scorer, its name, how many outputs passed, and out of how many
    crash: str = ""  # why there is no finished run


def run_eval(answer: Path, env: dict[str, str]) -> Run:
    """Run the evals in ``answer`` in a new process, with the variables in ``env`` set."""
    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run(
            [sys.executable, "-m", "evalkit", "run", str(answer), "-q", "--no-baseline", "-o", "runs"], cwd=folder,
            env={**os.environ, **env, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"},
            capture_output=True, text=True, encoding="utf-8")
        saved = [json.loads(path.read_text(encoding="utf-8")) for path in Path(folder).glob("runs/*/*/run.json")]
    errors = done.stderr.strip().splitlines()
    # A broken file can exit 1 too, like an eval that did its job. It leaves a traceback, or no saved run.
    if done.returncode not in (0, 1) or not saved or "Traceback (most recent call last):" in errors:
        crash = errors[-1].removeprefix("evalkit: error: ") if errors else "it stopped before the run was finished"
        return Run(done.returncode, [], [], crash)
    failed_checks = [line.partition(": ")[2] for line in errors if line.startswith("FAIL ")]
    passed = [(name, s["n_passed"], s["n"]) for run in saved for name, s in run["summary"].items()]
    return Run(done.returncode, failed_checks, passed)


def crash_line(answer: Path, run: Run, env: dict[str, str], when: str = "") -> str:
    command = " ".join([*(f"{name}={value}" for name, value in env.items()), "evalkit run", shlex.quote(str(answer))])
    crash = run.crash.replace(f"{answer}:", "line ", 1)  # the path is in the command
    stop = "" if crash.endswith((".", "?", "!")) else "."
    return f"{answer.name} does not run{when}: {crash}{stop} To see it yourself: {command}"


def check_versions(answer: Path, variable: str, right: str, wrong: dict[str, str]) -> list[str]:
    """The problems of an eval that must pass the ``right`` version and fail each ``wrong`` one."""
    run = run_eval(answer, {variable: right})
    if run.crash:
        return [crash_line(answer, run, {variable: right})]
    problems = []
    if run.exit_code != 0:
        problems.append(f"{right} fails: evalkit run exits 1, expected 0. {right} makes no mistakes, so look for one "
                        f"in the eval. evalkit says: {'; '.join(run.failed_checks)}")
    for version, fault in wrong.items():
        run = run_eval(answer, {variable: version})
        if run.crash:
            problems.append(crash_line(answer, run, {variable: version}, f" with {version}"))
        elif run.exit_code == 0:
            low = [score for score in run.passed if score[1] < score[2]]
            why = "The scores show the fault, but the eval accepts them" if low else "No score shows the fault"
            scores = ", ".join(f"{name} passed {n} of {total}" for name, n, total in low or run.passed)
            problems.append(f"{version} got through: evalkit run exits 0, expected 1. {fault} {why}: {scores}.")
    return problems


def check_clock(answer: Path) -> list[str]:
    return check_versions(answer, "CLOCK", "good", {
        "chatty": "It answers in a sentence, not with the time alone.",
        "morning_only": "It takes pm for am.",
        "no_midnight": "It crashes on midnight.",
    })


@dataclass(frozen=True)
class PackingOutput:
    """An output for the learner's scorer, and what is right about it."""

    text: str
    needed: list[str] | None
    missing: list[str]
    why: str


NOTHING_NEEDED = "A trip without needed things is a mistake in the data."
PACKING_OUTPUTS = [
    PackingOutput("Water, a map and a coat.", ["water", "map", "coat"], [],
                  "All three are there: capital letters and commas do not matter."),
    PackingOutput("Water and maple syrup.", ["water", "map", "coat"], ["map", "coat"],
                  'Only the water is there: "maple" is not a map.'),
    PackingOutput("a tent", ["tent", "rope"], ["rope"], "One of the two things is there."),
    PackingOutput("a tent", None, [], NOTHING_NEEDED),
    PackingOutput("a tent", [], [], NOTHING_NEEDED),
]


def packing_problem(output: PackingOutput, score: Score, complete: Score) -> str:
    """What is wrong with the score of one output, or an empty string. ``complete`` is the score of a complete list."""
    if not output.needed:
        return "" if score.error else f"the value is {score.value:.2f}, expected an error. {output.why}"
    if score.error:
        return f"the scorer crashes: {score.error.removeprefix('scorer error: ')}"
    share = 1 - len(output.missing) / len(output.needed)
    if abs(score.value - share) > 0.01:  # a rounded share is fine
        return f"the value is {score.value:.2f}, expected {share:.2f}. {output.why}"
    names = ", ".join(output.missing)
    if score.passed and output.missing:
        return f"it passes, expected a fail, because {names} {'are' if len(output.missing) > 1 else 'is'} missing."
    if not score.passed and not output.missing:
        return "it fails, expected a pass, because nothing is missing."
    if not set(output.missing) <= set(re.findall(r"\w+", score.reason.lower())):
        return f'the reason is "{score.reason}", expected it to name {names}.'
    if output.missing and score.reason == complete.reason:
        return f'the reason is "{score.reason}", the same as when nothing is missing.'
    return ""


def check_packing(answer: Path) -> list[str]:
    run = run_eval(answer, {})
    if run.crash:
        return [crash_line(answer, run, {})]
    scorers = [scorer for ev in load_evals(str(answer)) for scorer in ev.scorers]
    if len(scorers) != 1:
        return [f"{answer.name} has {len(scorers)} scorers in its Eval, expected only the one you wrote."]
    cases = Dataset([Example(str(i), output.text, output.needed) for i, output in enumerate(PACKING_OUTPUTS)])
    scores = [next(iter(result.scores.values())) for result in Runner(lambda text: text, scorers).run(cases)]
    problems = []
    for output, score in zip(PACKING_OUTPUTS, scores):
        problem = packing_problem(output, score, complete=scores[0])
        if problem:
            needed = f"needed {', '.join(output.needed)}" if output.needed else f"with expected={output.needed}"
            problems.append(f'output "{output.text}", {needed}: {problem}')
    return problems


def check_blurbs(answer: Path) -> list[str]:
    return check_versions(answer, "WRITER", "careful", {
        "careless": "Now and then it gives away the ending of one film.",
    })


# For each exercise, its check and what a right answer does.
EXERCISES: dict[str, tuple[Callable[[Path], list[str]], str]] = {
    "clock": (check_clock, "The eval passes good, and catches chatty, morning_only and no_midnight."),
    "packing": (check_packing, f"The scorer is right about all {len(PACKING_OUTPUTS)} outputs."),
    "blurbs": (check_blurbs, "The eval passes careful, and catches careless."),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Check your answer to an exercise.")
    parser.add_argument("name", choices=EXERCISES, help="the exercise")
    parser.add_argument("--solution", action="store_true", help="check the worked solution, not your answer")
    args = parser.parse_args()
    check, success = EXERCISES[args.name]
    folder = Path(__file__).resolve().parent / args.name
    problems = check(folder / ("solution.py" if args.solution else "answer.py"))
    for line in problems or [f"right. {success}"]:
        print(f"{args.name}: {line}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
