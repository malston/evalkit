"""Incomplete runs: what Ctrl-C, a kill or a full disk leaves of ``evalkit run``, and what evalkit does with it."""
import dataclasses
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evalkit import Dataset, ExactMatch, Example, Runner, RunResult
from evalkit.cli import main

HERE = Path(__file__).parent

# The tasks answer the first trials at once. The others say in a file that they run, and wait for the file "go".
EVAL_FILE = """
import asyncio, itertools, subprocess, sys, time
from pathlib import Path
from evalkit import Dataset, Eval, ExactMatch, Example, Score, scorer

HOME = Path(__file__).parent
CASES = Dataset([Example(c, c, c) for c in "abcd"], name="letters")
calls = itertools.count(1)  # threads can share it

def log(line):
    with (HOME / "log").open("a") as f:
        f.write(line + "\\n")

def waits(text):
    log("call " + text)
    return next(calls) > {fast}

def sync_task(text):
    if waits(text):
        while not (HOME / "go").exists():
            time.sleep(0.01)
    return text

async def async_task(text):
    if waits(text):
        while not (HOME / "go").exists():
            await asyncio.sleep(0.01)
    return text

{code}
"""


STARTED = []


@pytest.fixture(autouse=True)
def each_test_ends(tmp_path):
    """Stops a test that waits for something that never comes, and the processes that a failed test leaves."""
    def give_up(signum, frame):
        (tmp_path / "go").touch()  # Python can't stop the threads that wait for it
        pytest.fail("the test did not end within a minute")

    before = signal.signal(signal.SIGALRM, give_up)
    signal.alarm(60)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, before)
    while STARTED:
        process = STARTED.pop()
        if process.poll() is None:  # the test failed
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate()


def write_evals(folder, code, fast=2):
    (folder / "evals.py").write_text(EVAL_FILE.format(code=code, fast=fast))
    return str(folder / "evals.py")


def start(folder, code, *flags, fast=2, before=()):
    """``evalkit run`` in a process of its own, which heeds Ctrl-C also when the one that runs the tests ignores it."""
    command = [*before] or [sys.executable, "-m", "evalkit"]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(HERE.parent / "src"), str(HERE)])}
    ours = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        process = subprocess.Popen(
            [*command, "run", write_evals(folder, code, fast), "-o", str(folder / "runs"), *flags],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True)
        STARTED.append(process)
        return process
    finally:
        signal.signal(signal.SIGINT, ours)


def wait_until(happened, process):
    end = time.monotonic() + 30
    while not happened():
        assert process.poll() is None, process.communicate()
        assert time.monotonic() < end, "nothing happened for half a minute"
        time.sleep(0.005)


def run_dirs(folder, name="slow"):
    home = folder / "runs" / name
    return sorted(home.iterdir()) if home.exists() else []


def only_run(folder, name="slow"):
    [run_dir] = run_dirs(folder, name)
    return run_dir


def lines_of(folder, name="slow"):
    return sum(len((run / "results.jsonl").read_text().splitlines()) for run in run_dirs(folder, name)
               if (run / "results.jsonl").exists())


def log(folder):
    return (folder / "log").read_text().splitlines() if (folder / "log").exists() else []


def has_started(folder, done, calls):
    """The moment at which ``done`` trials are saved and ``calls`` of the task have begun."""
    return lambda: lines_of(folder) == done and len(log(folder)) == calls


def files(folder):
    return sorted(file.name for file in folder.iterdir())


SLOW = "slow = Eval('slow', CASES, {kind}_task, [ExactMatch()], runner_options={{'concurrency': 3}})"
each_kind = pytest.mark.parametrize("kind", ["sync", "async"])
WAITING = "evalkit: stopping; waiting for the tasks that are still running\n"


def interrupted(saved, planned, run_dir):
    return f"evalkit: interrupted: {saved} of {planned} trials saved in {run_dir}\n"


def report_of(run_dir, capsys):
    capsys.readouterr()
    assert main(["report", str(run_dir)]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    return out


# ---- while a run goes on ---------------------------------------------------

LOOKS = """
def looks(text):
    [run] = (HOME / "runs" / "live").iterdir()
    (HOME / f"seen{len(list(HOME.glob('seen*')))}").write_text(
        (run / "run.json").read_text() + "\\0" + (run / "results.jsonl").read_text())
    return text
live = Eval("live", CASES, looks, [ExactMatch()], trials=2, runner_options={"concurrency": 1}, max_error_rate=0.2,
            run_facts={"prompt": "p1"}, match_facts=["prompt"], thresholds={"exact_match": 0.5})
"""
LIVE_CONFIG = {
    "task": "live", "scorers": ["exact_match"], "concurrency": 1, "timeout_s": None, "retries": 0, "trials": 2,
    "case_threshold": 0.5, "required": [], "weights": {"exact_match": 1.0}, "eval": "live",
    "run_facts": {"prompt": "p1"}, "match_facts": ["prompt"], "selection": {"limit": 2}, "max_error_rate": 0.2,
    "thresholds": {"exact_match": 0.5}}


def test_the_files_during_a_run(tmp_path, capsys):
    before = datetime.now(timezone.utc)
    assert main(["run", write_evals(tmp_path, LOOKS), "--limit", "2", "-q", "-o", str(tmp_path / "runs")]) == 0
    run_dir = only_run(tmp_path, "live")
    seen = [(tmp_path / f"seen{i}").read_text().split("\0") for i in range(4)]
    assert [meta for meta, _ in seen] == [seen[0][0]] * 4
    meta = json.loads(seen[0][0])
    whole = json.loads((run_dir / "run.json").read_text())
    assert list(meta.items()) == [
        ("run_id", run_dir.name), ("started_at", whole["started_at"]), ("dataset", whole["dataset"]),
        ("config", LIVE_CONFIG), ("incomplete", True), ("planned_trials", 4)]
    assert list(meta["config"]) == list(LIVE_CONFIG) == list(whole["config"])
    assert "incomplete" not in whole and "planned_trials" not in whole
    # Each trial is there once it is graded, with the line that it has at the end.
    lines = (run_dir / "results.jsonl").read_text().splitlines(True)
    assert [results for _, results in seen] == ["".join(lines[:n]) for n in range(4)]
    # The name has the time of the start.
    started = datetime.strptime(run_dir.name[:19] + "000", "%Y%m%dT%H%M%S.%f").replace(tzinfo=timezone.utc)
    assert (started - before).total_seconds() > -0.001 and "Report: " in capsys.readouterr().out


def test_the_results_end_up_in_dataset_order(tmp_path):
    code = """
async def last_first(text):
    await asyncio.sleep(0.05 * ("dcba".index(text)))
    return text
slow = Eval("slow", CASES, last_first, [ExactMatch()])
"""
    assert main(["run", write_evals(tmp_path, code), "-q", "-o", str(tmp_path / "runs")]) == 0
    assert [r.example.id for r in RunResult.load(only_run(tmp_path))] == list("abcd")


# Runs evalkit and tells of each file that takes the place of another. With a name and a number, it also sends
# itself a real Ctrl-C when that event comes for the n-th time.
WATCH = """
import os, signal, sys
from collections import Counter
from evalkit.cli import main
moment, runs = os.environ.get("MOMENT", ""), sys.argv[sys.argv.index("-o") + 1]
seen = Counter()
def watch(event, args):
    if event not in ("os.rename", "open", "os.mkdir") or not str(args[0]).startswith(runs):
        return
    path = args[1] if event == "os.rename" else args[0]
    name = f"{event} {os.path.basename(str(path)) if event != 'os.mkdir' else str(path).split(os.sep)[-2]}"
    seen[name] += 1
    if event == "os.rename":
        print(name, file=sys.stderr)
    if f"{name} {seen[name]}" == moment:
        os.kill(os.getpid(), signal.SIGINT)
sys.addaudithook(watch)
sys.exit(main())
"""
QUICK = "slow = Eval('slow', CASES, sync_task, [ExactMatch()])"


def test_each_file_is_replaced_in_one_step_and_run_json_after_the_results(tmp_path):
    process = start(tmp_path, QUICK, fast=9, before=[sys.executable, "-c", WATCH])
    _, err = process.communicate(timeout=60)
    assert process.returncode == 0
    assert err.splitlines() == [f"os.rename {name}" for name in ("results.jsonl", "run.json") * 2 + ("report.md",)]
    assert files(only_run(tmp_path)) == ["report.md", "results.jsonl", "run.json"]


def test_a_runner_in_python_gives_a_whole_result_and_writes_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = Runner(str, [ExactMatch()]).run(Dataset([Example("a", "x", "x")]))
    assert (run.incomplete, run.planned_trials, files(tmp_path)) == (False, None, [])
    assert [f.name for f in dataclasses.fields(RunResult)][-2:] == ["config", "planned_trials"]


OWN_ARUN = """
from evalkit import ExampleResult, Runner, RunResult

class OwnRunner(Runner):
    async def arun(self, dataset):
        results = []
        for ex in dataset:
            results.append(ExampleResult(ex, ex.input, {{"exact_match": ExactMatch().score(ex, ex.input)}}, 0.0))
            if {calls_on_result}:
                self.on_result(results[-1])
        return RunResult(results, ["exact_match"], dataset.name, dataset.fingerprint, "mine", "today", 0.5)

class OwnEval(Eval):
    def runner(self, **options):
        return OwnRunner(self.task, self.scorers, trials=options["trials"], on_result=options["on_result"])

slow = OwnEval("slow", CASES, sync_task, [ExactMatch()], max_error_rate=0.2, run_facts={{"prompt": "p1"}},
               match_facts=["prompt"], thresholds={{"exact_match": 0.5}})
"""


@pytest.mark.parametrize("calls_on_result", [True, False])
def test_a_runner_with_its_own_arun_is_saved_at_its_end(tmp_path, capsys, calls_on_result):
    file = write_evals(tmp_path, OWN_ARUN.format(calls_on_result=calls_on_result))
    assert main(["run", file, "--limit", "2", "-o", str(tmp_path / "runs")]) == 0
    out, err = capsys.readouterr()
    run_dir = only_run(tmp_path)
    assert err == "" and f"Report: {run_dir / 'report.md'}" in out
    assert (run_dir.name, files(run_dir)) == ("mine", ["report.md", "results.jsonl", "run.json"])
    run = RunResult.load(run_dir)
    assert [r.example.id for r in run] == ["a", "b"]
    assert run.config == {
        "eval": "slow", "run_facts": {"prompt": "p1"}, "match_facts": ["prompt"], "selection": {"limit": 2},
        "max_error_rate": 0.2, "thresholds": {"exact_match": 0.5}}


def test_each_part_of_a_run_in_two_parts_loads(tmp_path):
    code = """
from evalkit import Runner
class TwoParts(Runner):
    async def arun(self, dataset):
        run, rest = [await super(TwoParts, self).arun(part) for part in (dataset[:3], dataset[3:])]
        run.results += rest.results
        return run
class InTwoParts(Eval):
    def runner(self, **options):
        return TwoParts(self.task, self.scorers, on_result=options["on_result"])
slow = InTwoParts("slow", CASES, sync_task, [ExactMatch()])
"""
    assert main(["run", write_evals(tmp_path, code, fast=9), "-q", "-o", str(tmp_path / "runs")]) == 0
    assert [len(RunResult.load(run_dir, allow_incomplete=True)) for run_dir in run_dirs(tmp_path)] == [4, 1]


# ---- Ctrl-C ----------------------------------------------------------------

@each_kind
def test_ctrl_c_keeps_the_finished_trials(tmp_path, capsys, kind):
    process = start(tmp_path, SLOW.format(kind=kind))
    wait_until(has_started(tmp_path, done=2, calls=4), process)
    process.send_signal(signal.SIGINT)
    waiting = ""
    if kind == "sync":  # Python can't stop a thread, so evalkit has to wait for it
        waiting = process.stderr.readline()
        (tmp_path / "go").touch()
    out, err = process.communicate(timeout=60)
    run_dir = only_run(tmp_path)
    assert (process.returncode, out) == (-signal.SIGINT, "")
    assert waiting + err == (WAITING if kind == "sync" else "") + interrupted(2, 4, run_dir)
    assert files(run_dir) == ["report.md", "results.jsonl", "run.json"]
    run = RunResult.load(run_dir, allow_incomplete=True)
    assert (len(run), run.incomplete, run.planned_trials) == (2, True, 4)
    assert (run_dir / "report.md").read_text(encoding="utf-8") == report_of(run_dir, capsys)


def test_a_shell_reads_130_and_stops_its_script(tmp_path):
    script = f'"{sys.executable}" -m evalkit "$@"; echo "exit $?"'
    process = start(tmp_path, SLOW.format(kind="async"), before=["bash", "-c", f"trap : INT; {script}", "bash"])
    wait_until(has_started(tmp_path, done=2, calls=4), process)
    os.killpg(process.pid, signal.SIGINT)
    assert process.communicate(timeout=60) == ("exit 130\n", interrupted(2, 4, only_run(tmp_path)))


CHILD = """
def child(text):
    if waits(text):
        # At the default action of SIGINT: Python can see a Ctrl-C that comes just before a sleep only after it.
        there = ("import pathlib, signal, sys, time; signal.signal(signal.SIGINT, signal.SIG_DFL); "
                 "pathlib.Path(sys.argv[1]).touch(); time.sleep(60)")
        subprocess.run([sys.executable, "-c", there, HOME / f"child-{text}"], check=True, stderr=subprocess.DEVNULL)
    return text
slow = Eval("slow", CASES, child, [ExactMatch()], runner_options={"concurrency": 2, "retries": 2, "backoff_s": 0})
"""


def test_a_child_process_that_gets_the_same_ctrl_c_is_no_error_and_no_retry(tmp_path):
    process = start(tmp_path, CHILD)
    wait_until(lambda: lines_of(tmp_path) == 2 and len(list(tmp_path.glob("child-*"))) == 2, process)
    os.killpg(process.pid, signal.SIGINT)
    _, err = process.communicate(timeout=50)
    assert err == WAITING + interrupted(2, 4, only_run(tmp_path))
    assert len(log(tmp_path)) == 4 and lines_of(tmp_path) == 2


# Each task catches the cancellation that Ctrl-C brings, and goes on in another way.
STUBBORN = """
@scorer
async def graded(example, output):
    log("score")
    if {in_scorer} and output == "d":
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            pass
    return True
async def stubborn(text):
    log("call")
    if text == "d" and not {in_scorer}:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            {then}
    return text
slow = Eval("slow", CASES, stubborn, [graded], runner_options={{"concurrency": 1, "retries": 3, "backoff_s": 0, **{more}}})
"""


@pytest.mark.parametrize("more", [{}, {"timeout_s": 90}], ids=["", "with a timeout"])
@pytest.mark.parametrize("in_scorer, then, scored", [
    (False, "return 'partial'", 3), (False, "raise RuntimeError('stopped')", 3), (True, "pass", 4)],
    ids=["returns", "raises", "the scorer returns"])
def test_a_trial_that_catches_the_cancellation_is_not_saved_scored_or_tried_again(tmp_path, in_scorer, then, scored,
                                                                                  more):
    process = start(tmp_path, STUBBORN.format(in_scorer=in_scorer, then=then, more=more))
    wait_until(lambda: lines_of(tmp_path) == 3 and len(log(tmp_path)) == 4 + scored, process)
    process.send_signal(signal.SIGINT)
    _, err = process.communicate(timeout=50)
    if more and "raise" in then:  # asyncio itself reports the error of a task that nobody waits for any more
        assert err.startswith("unhandled exception during asyncio.run() shutdown\n")
        err = err.partition("\nRuntimeError: stopped\n")[2]
    assert (process.returncode, err) == (-signal.SIGINT, interrupted(3, 4, only_run(tmp_path)))
    assert (log(tmp_path).count("call"), log(tmp_path).count("score")) == (4, scored)
    assert lines_of(tmp_path) == 3


def test_a_second_ctrl_c_ends_the_wait_and_loses_no_line(tmp_path):
    process = start(tmp_path, SLOW.format(kind="sync"))
    wait_until(has_started(tmp_path, done=2, calls=4), process)
    process.send_signal(signal.SIGINT)
    assert process.stderr.readline() == WAITING
    time.sleep(0.2)  # nothing shows when Python begins to wait for the threads, just after that line
    process.send_signal(signal.SIGINT)
    assert process.stderr.readline() == interrupted(2, 4, only_run(tmp_path))
    (tmp_path / "go").touch()  # Python itself still waits for the threads
    assert process.communicate(timeout=60) == ("", "")
    assert process.returncode == -signal.SIGINT and lines_of(tmp_path) == 2


def test_several_evals_and_ctrl_c_in_the_second(tmp_path, capsys):
    code = "\n".join([QUICK.replace("slow", "first"), SLOW.format(kind="async"), QUICK.replace("slow", "third")])
    process = start(tmp_path, code, fast=6)
    wait_until(has_started(tmp_path, done=2, calls=8), process)
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=60)
    assert (process.returncode, err) == (-signal.SIGINT, interrupted(2, 4, only_run(tmp_path)))
    assert len(RunResult.load(only_run(tmp_path, "first"))) == 4 and "Run " in out
    assert run_dirs(tmp_path, "third") == []


@pytest.mark.parametrize("moment, whole", [
    ("os.rename results.jsonl 2", False), ("os.rename run.json 2", False), ("open report.md.tmp 1", True),
    ("os.rename report.md 1", True), ("os.mkdir after 1", True)])
def test_ctrl_c_after_the_last_trial(tmp_path, monkeypatch, moment, whole):
    monkeypatch.setenv("MOMENT", moment)
    process = start(tmp_path, QUICK + "\nafter = Eval('after', CASES, sync_task, [ExactMatch()])", fast=9,
                    before=[sys.executable, "-c", WATCH])
    _, err = process.communicate(timeout=60)
    run_dir = only_run(tmp_path)
    assert process.returncode == -signal.SIGINT
    assert [line for line in err.splitlines(True) if not line.startswith("os.rename")] == [interrupted(4, 4, run_dir)]
    run = RunResult.load(run_dir, allow_incomplete=True)
    assert (len(run), run.incomplete) == (4, not whole) and not list(run_dir.glob("*.tmp"))
    if not whole:
        assert "**Incomplete: 4 of 4 trials finished.**" in (run_dir / "report.md").read_text(encoding="utf-8")
    assert [json.loads(p.read_text()) for p in (tmp_path / "runs" / "after").glob("*/run.json")] == []


def test_ctrl_c_still_ends_evalkit_by_the_signal_when_the_run_folder_is_gone(tmp_path):
    process = start(tmp_path, SLOW.format(kind="async"))
    wait_until(has_started(tmp_path, done=2, calls=4), process)
    only_run(tmp_path).rename(tmp_path / "moved")
    process.send_signal(signal.SIGINT)
    _, err = process.communicate(timeout=60)
    assert process.returncode == -signal.SIGINT and "evalkit: " not in err
    assert len(RunResult.load(tmp_path / "moved", allow_incomplete=True)) == 2


def test_ctrl_c_says_what_is_saved_when_the_report_cannot_be_written(tmp_path):
    code = """
async def half_a_character(text):
    return await async_task(text) + " \\ud800"
slow = Eval("slow", CASES, half_a_character, [ExactMatch()], runner_options={'concurrency': 3})
"""
    process = start(tmp_path, code)
    wait_until(has_started(tmp_path, done=2, calls=4), process)
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=60)
    run_dir = only_run(tmp_path)
    assert (process.returncode, out) == (-signal.SIGINT, "")
    problem = "; can't write report.md: 'utf-8' codec can't encode character '\\ud800' in position N: surrogates not allowed"
    assert re.sub(r"position \d+", "position N", err) == interrupted(2, 4, f"{run_dir}{problem}")
    assert files(run_dir) == ["results.jsonl", "run.json"]
    assert len(RunResult.load(run_dir, allow_incomplete=True)) == 2


def test_a_run_that_ignores_ctrl_c_goes_on(tmp_path):
    process = start(tmp_path, SLOW.format(kind="async"),
                    before=["bash", "-c", f'trap "" INT; exec "{sys.executable}" -m evalkit "$@"', "bash"])
    wait_until(has_started(tmp_path, done=2, calls=4), process)
    process.send_signal(signal.SIGINT)
    (tmp_path / "go").touch()
    _, err = process.communicate(timeout=60)
    assert (process.returncode, err) == (0, "") and len(RunResult.load(only_run(tmp_path))) == 4


# ---- a kill ----------------------------------------------------------------

@each_kind
def test_a_kill_keeps_the_finished_trials(tmp_path, capsys, kind):
    process = start(tmp_path, SLOW.format(kind=kind))
    wait_until(has_started(tmp_path, done=2, calls=4), process)
    process.kill()
    process.communicate(timeout=60)
    run_dir = only_run(tmp_path)
    assert files(run_dir) == ["results.jsonl", "run.json"]
    assert len(RunResult.load(run_dir, allow_incomplete=True)) == 2
    assert "**Incomplete: 2 of 4 trials finished.**" in report_of(run_dir, capsys)
    # The next run goes past it.
    (tmp_path / "go").touch()
    assert main(["run", str(tmp_path / "evals.py"), "-q", "-o", str(tmp_path / "runs")]) == 0
    assert "\nPassed over 1 incomplete run.\n" in capsys.readouterr().out


# Files can't grow past a limit for a while, which leaves half a line, as a full disk can.
FULL = """
import resource
def limit(size):
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
def fills(text):
    log(text)
    [run] = (HOME / "runs" / "slow").iterdir()
    if text in {full!r}:
        limit((run / "results.jsonl").stat().st_size + 50)
    else:
        limit(resource.getrlimit(resource.RLIMIT_FSIZE)[1])
    while text == {stop!r}:
        time.sleep(0.01)
    return text
slow = Eval("slow", CASES, fills, [ExactMatch()], runner_options={{"concurrency": 1}})
"""


def cant_write(run_dir):
    return (f"evalkit: can't write {run_dir / 'results.jsonl'}: File too large. The run goes on, and evalkit saves "
            "all its results at the end\n")


def test_a_failed_write_loses_no_line_and_a_kill_after_it_leaves_a_run_that_loads(tmp_path):
    process = start(tmp_path, FULL.format(full="b", stop="d"))
    wait_until(lambda: len(log(tmp_path)) == 4, process)
    process.kill()
    _, err = process.communicate(timeout=60)
    run_dir = only_run(tmp_path)
    assert err == cant_write(run_dir)
    assert [r.example.id for r in RunResult.load(run_dir, allow_incomplete=True)] == ["a", "b", "c"]


def test_a_kill_while_writes_fail_leaves_a_run_that_loads(tmp_path):
    process = start(tmp_path, FULL.format(full="bcd", stop="d"))
    wait_until(lambda: len(log(tmp_path)) == 4, process)
    process.kill()
    _, err = process.communicate(timeout=60)
    run_dir = only_run(tmp_path)
    assert err == cant_write(run_dir)  # once, not for each trial
    assert not (run_dir / "results.jsonl").read_text().endswith("\n")
    assert [r.example.id for r in RunResult.load(run_dir, allow_incomplete=True)][:1] == ["a"]


def test_a_run_with_a_failed_write_is_whole_at_its_end(tmp_path):
    process = start(tmp_path, FULL.format(full="b", stop=""))
    out, err = process.communicate(timeout=60)
    run_dir = only_run(tmp_path)
    assert (process.returncode, err) == (0, cant_write(run_dir)) and "exact_match | 100.0%" in out
    assert [r.example.id for r in RunResult.load(run_dir)] == list("abcd")


def test_a_run_folder_that_cannot_be_written_stops_before_a_task_of_that_eval(tmp_path, capsys):
    code = """
def close_the_next(text):
    (HOME / "runs" / "after").chmod(0o500)
    log(text)
    return text
slow = Eval("slow", CASES, close_the_next, [ExactMatch()])
after = Eval("after", CASES, sync_task, [ExactMatch()])
"""
    if os.geteuid() == 0:
        pytest.skip("root can write to a folder without write permission")
    try:
        assert main(["run", write_evals(tmp_path, code), "-q", "-o", str(tmp_path / "runs")]) == 2
    finally:
        (tmp_path / "runs" / "after").chmod(0o700)
    err = capsys.readouterr().err
    assert re.fullmatch(rf"evalkit: error: Eval 'after': can't save runs in {tmp_path}/runs/after: Permission denied\n", err)
    assert sorted(log(tmp_path)) == list("abcd") and run_dirs(tmp_path, "after") == []
    assert len(RunResult.load(only_run(tmp_path))) == 4


# ---- reading what is there -------------------------------------------------

CASES = Dataset([Example(c, c, c, tags=["t"]) for c in "abcd"], name="letters")


def saved_run(folder, name, *, finished=None, trials=1, right="abcd", **config):
    """A saved run of four cases, or what an interrupted one leaves when only ``finished`` trials are done."""
    def task(text):
        return text if text in right else "?"
    run = Runner(task, [ExactMatch()], trials=trials, name="slow").run(CASES)
    run.run_id = name
    run.config.update(config)
    if finished is not None:
        run = dataclasses.replace(run, results=run.results[:finished], planned_trials=len(run), duration_s=None)
    return run.save(folder)


def edit(run_dir, file, change):
    (run_dir / file).write_text(change((run_dir / file).read_text()))


def test_load_refuses_an_incomplete_run_unless_it_is_asked_for(tmp_path):
    run_dir = saved_run(tmp_path, "cut", finished=3, trials=2)
    with pytest.raises(ValueError) as exc:
        RunResult.load(run_dir)
    assert not isinstance(exc.value, json.JSONDecodeError)
    assert str(exc.value) == (f"{run_dir} is an incomplete run; RunResult.load(folder, allow_incomplete=True) gives "
                              "its finished trials")
    run = RunResult.load(run_dir, allow_incomplete=True)
    assert [(r.example.id, r.trial) for r in run] == [("a", 1), ("a", 2), ("b", 1)]
    assert (run.incomplete, run.planned_trials, run.duration_s, run.trials) == (True, 8, None, 2)


def test_a_whole_run_loads_the_same_with_the_option(tmp_path):
    run_dir = saved_run(tmp_path, "whole")
    assert RunResult.load(run_dir, allow_incomplete=True) == RunResult.load(run_dir)


def test_an_incomplete_run_that_is_saved_again_stays_incomplete(tmp_path):
    first = saved_run(tmp_path, "cut", finished=3)
    again = RunResult.load(first, allow_incomplete=True).save(tmp_path / "again")
    assert [(again / f).read_text() == (first / f).read_text() for f in ("run.json", "results.jsonl")] == [True] * 2
    assert json.loads((again / "run.json").read_text())["incomplete"] is True


CUT = {  # what is at the end of results.jsonl, and how many trials then load
    "cut off": (lambda text: text[:-20], 2),
    "only its line break is missing": (lambda text: text[:-1], 3),
    "one character": (lambda text: text + "{", 3),
    "nothing at all": (lambda text: "", 0),
}


@pytest.mark.parametrize("change, left", CUT.values(), ids=CUT)
def test_a_last_line_that_was_cut_off_is_left_out(tmp_path, change, left):
    run_dir = saved_run(tmp_path, "cut", finished=3)
    edit(run_dir, "results.jsonl", change)
    assert len(RunResult.load(run_dir, allow_incomplete=True)) == left


def cut_line(n, end="\n"):
    def change(text):
        lines = text.splitlines()
        lines[n] = lines[n][:8]
        return "\n".join(lines) + end
    return change


CUT_LINE = "JSONDecodeError: Unterminated string starting at: line 1 column 8 (char 7)"
DAMAGE = {
    "a broken line in the middle": ("results.jsonl", cut_line(1), CUT_LINE),
    "a broken line in the middle and a cut one": ("results.jsonl", lambda text: cut_line(1, "")(text)[:-9], CUT_LINE),
    "a broken last line with its line break": ("results.jsonl", cut_line(-1), CUT_LINE),
    "more results than planned": ("results.jsonl", lambda text: text * 2,
                                  "ValueError: results.jsonl has 6 result(s), but run.json plans 4"),
    "no planned trials": ("run.json", lambda text: text.replace("planned_trials", "x"), "KeyError: 'planned_trials'"),
}


@pytest.mark.parametrize("file, change, reason", DAMAGE.values(), ids=DAMAGE)
def test_a_damaged_incomplete_run_is_still_damaged(tmp_path, capsys, file, change, reason):
    run_dir = saved_run(tmp_path, "cut", finished=3)
    edit(run_dir, file, change)
    with pytest.raises(Exception) as exc:
        RunResult.load(run_dir, allow_incomplete=True)
    assert f"{type(exc.value).__name__}: {exc.value}" == reason
    capsys.readouterr()
    assert main(["report", str(run_dir)]) == 2
    assert capsys.readouterr() == ("", f"evalkit: error: {run_dir} is not a saved evalkit run ({reason})\n")


def test_a_whole_run_with_a_cut_last_line_is_damaged_with_the_option_too(tmp_path):
    run_dir = saved_run(tmp_path, "whole")
    edit(run_dir, "results.jsonl", lambda text: text[:-20])
    for options in ({}, {"allow_incomplete": True}):
        with pytest.raises(json.JSONDecodeError) as exc:
            RunResult.load(run_dir, **options)
        assert exc.value.doc.startswith('{"id": "d"')


def at_the_moment(folder, moment):
    """The folder of a run as a kill at ``moment`` leaves it."""
    run_dir = saved_run(folder, "killed", finished=0 if "first" in moment else 3)
    if moment == "before the first run.json":
        (run_dir / "run.json").rename(run_dir / "run.json.tmp")
    elif moment == "only the folder, first":
        for file in run_dir.iterdir():
            file.unlink()
    elif moment == "without results.jsonl, first":
        (run_dir / "results.jsonl").unlink()
    elif moment == "while the last results.jsonl is written":
        (run_dir / "results.jsonl.tmp").write_text((run_dir / "results.jsonl").read_text()[:100])
    elif moment == "between the two last files":
        whole = saved_run(folder.parent / "other", "killed")
        (whole / "results.jsonl").replace(run_dir / "results.jsonl")
        (run_dir / "run.json.tmp").write_text("{")
    return run_dir


@pytest.mark.parametrize("moment, finished", [
    ("only the folder, first", None), ("before the first run.json", None), ("without results.jsonl, first", 0),
    ("before the first trial", 0), ("after a trial", 3), ("while the last results.jsonl is written", 3),
    ("between the two last files", 4)])
def test_a_kill_at_any_moment_leaves_no_run_or_an_incomplete_one(tmp_path, capsys, moment, finished):
    run_dir = at_the_moment(tmp_path / "runs" / "slow", moment)
    if finished is None:
        with pytest.raises(FileNotFoundError, match="missing run.json"):
            RunResult.load(run_dir, allow_incomplete=True)
    else:
        assert len(RunResult.load(run_dir, allow_incomplete=True)) == finished
        assert f"\n\n**Incomplete: {finished} of 4 trials finished.**\n\n" in report_of(run_dir, capsys)
    capsys.readouterr()
    assert main(["run", write_evals(tmp_path, QUICK, fast=9), "-q", "-o", str(tmp_path / "runs")]) == 0
    out, err = capsys.readouterr()
    assert err == "" and out.count("Passed over 1 incomplete run.\n") == (finished is not None)
    assert "No previous run to compare against; this run is now the baseline." in out


# ---- the report ------------------------------------------------------------

def test_the_report_on_an_incomplete_run(tmp_path, capsys):
    run_dir = saved_run(tmp_path, "cut", finished=5, trials=3, right="b")
    edit(run_dir, "results.jsonl", lambda text: re.sub(r'"latency_s": [\d.e-]+', '"latency_s": 0.01', text))
    meta = json.loads((run_dir / "run.json").read_text())
    assert report_of(run_dir, capsys) == f"""\
# Eval report: slow

**Incomplete: 5 of 12 trials finished.**

- **Run:** `cut` ({meta['started_at']}, p50 0.01s, p95 0.01s)
- **Dataset:** letters, 5 of 12 trials, fingerprint `{CASES.fingerprint[:12]}`
- **Trials passed:** 2 of 5 (40.0%), rule: average score ≥ 50%
- **Errors:** 0 trials (0.0%); 0 in the task, 0 in scorers

## Scores

| scorer | pass rate | mean | passed | scorer errors |
|---|---:|---:|---:|---:|
| exact_match | 40.0% | 40.0% | 2/5 | 0 |

## Trials passed per case

| id | case verdict | exact_match |
|---|---:|---:|
| `a` | 0/3 | 0/3 |
| `b` | 2/2 | 2/2 |

## By tag

| tag | trials | exact_match |
|---|---:|---:|
| t | 5 | 40.0% |

## Failing `exact_match` (3 trials)

| id | trial | input | expected | output | reason |
|---|---:|---|---|---|---|
| `a` | 1 | `a` | `a` | `?` | `expected 'a', got '?'` |
| `a` | 2 | `a` | `a` | `?` | `expected 'a', got '?'` |
| `a` | 3 | `a` | `a` | `?` | `expected 'a', got '?'` |
"""


def test_one_trial_per_case_of_three_does_not_read_as_a_run_without_trials(tmp_path, capsys):
    run_dir = saved_run(tmp_path, "cut", finished=12, trials=3)
    edit(run_dir, "results.jsonl", lambda text: "".join(text.splitlines(True)[::3]))
    text = report_of(run_dir, capsys)
    assert "**Incomplete: 4 of 12 trials finished.**" in text and "- **Trials passed:** 4 of 4" in text
    assert "pass@k" not in text and "pass^k" not in text


@pytest.mark.parametrize("trials, columns", [(1, "scorer      |   mean |   pass |    passed | errors"),
                                             (3, "scorer      |   mean |   pass |    passed | errors")])
def test_the_summary_in_python_says_that_a_run_is_incomplete(tmp_path, trials, columns):
    run = RunResult.load(saved_run(tmp_path, "cut", finished=2, trials=trials), allow_incomplete=True)
    lines = run.format_summary().splitlines()
    assert lines[0] == (f"Run cut on 'letters' (incomplete: {2} of {4 * trials} trials finished, "
                        f"{'0 trials' if trials > 1 else 0} with errors (0.0%), 0 task errors)")
    assert lines[1] == columns


# ---- compare and --baseline ------------------------------------------------

def refusal(run_dir):
    return f"{run_dir} is an incomplete run, which can't be compared; 'evalkit report' shows its finished trials\n"


@pytest.mark.parametrize("finished", [0, 3, 4])
@pytest.mark.parametrize("command", ["compare CUT WHOLE", "compare WHOLE CUT -o FILE"])
def test_compare_refuses_an_incomplete_run(tmp_path, capsys, command, finished):
    paths = {"CUT": saved_run(tmp_path, "cut", finished=finished), "WHOLE": saved_run(tmp_path, "whole"),
             "FILE": tmp_path / "report.md"}
    capsys.readouterr()
    assert main([str(paths.get(word, word)) for word in command.split()]) == 2
    assert capsys.readouterr() == ("", f"evalkit: error: {refusal(paths['CUT'])}")
    assert not paths["FILE"].exists()


def test_an_incomplete_baseline_is_refused_before_a_task_of_any_eval(tmp_path, capsys):
    cut = saved_run(tmp_path, "cut", finished=3)
    code = QUICK + "\nafter = Eval('after', CASES, sync_task, [ExactMatch()])"
    assert main(["run", write_evals(tmp_path, code), "-o", str(tmp_path / "runs"), "--baseline", str(cut)]) == 2
    assert capsys.readouterr() == ("", f"evalkit: error: Eval 'slow': {refusal(cut)}")
    assert log(tmp_path) == [] and not (tmp_path / "runs").exists()


# ---- the search for the baseline -------------------------------------------

def next_run(folder, capsys, *flags, options=""):
    """What the next run says of its baseline and of the runs that it passed over, there and in its report."""
    capsys.readouterr()
    code = f"slow = Eval('slow', CASES, sync_task, [ExactMatch()]{options})"
    home = folder / f"evals{len(list(folder.glob('evals*')))}"
    home.mkdir()
    assert main(["run", write_evals(home, code, fast=99), "-q", "-o", str(folder / "runs"), *flags]) == 0
    out = capsys.readouterr().out
    over = [line for line in out.splitlines() if line.startswith("Passed over")]
    report = Path(re.search("^Report: (.*)$", out, re.M)[1]).read_text(encoding="utf-8")
    assert all(f"\n\n{line}\n\n" in report for line in over) and report.count("Passed over") == len(over)
    [baseline] = re.findall("^vs [^:]*|^No previous run.*", out, re.M)
    return baseline, over


FIRST = "No previous run to compare against; this run is now the baseline."


def test_the_search_goes_past_incomplete_runs_and_counts_the_newer_ones(tmp_path, capsys):
    home = tmp_path / "runs" / "slow"
    saved_run(home, "1", finished=3)
    saved_run(home, "2")
    assert next_run(tmp_path, capsys, "--limit", "4") == (FIRST, [])  # another selection
    [newest] = [run for run in home.iterdir() if len(run.name) > 1]
    newest.rename(home / "0")
    assert next_run(tmp_path, capsys)[1] == []  # the incomplete one is older than the baseline
    for run in home.iterdir():
        if len(run.name) > 1:
            run.rename(home / "2b")
    saved_run(home, "3", finished=0)
    saved_run(home, "4", finished=4)
    saved_run(home, "5", finished=3, trials=2)
    saved_run(home, "6", finished=3, selection={"limit": 1})
    assert next_run(tmp_path, capsys) == ("vs 2b", ["Passed over 2 incomplete runs."])


def test_the_line_on_facts_and_the_one_on_incomplete_runs_both_show(tmp_path, capsys):
    home, facts = tmp_path / "runs" / "slow", {"match_facts": ["judge"]}
    saved_run(home, "1", run_facts={"judge": "small"}, **facts)
    saved_run(home, "2", run_facts={"judge": "large"}, **facts)
    saved_run(home, "3", finished=2, run_facts={"judge": "large"}, **facts)
    options = ", run_facts={'judge': 'small'}, match_facts=['judge']"
    assert next_run(tmp_path, capsys, options=options) == ("vs 1", [
        "Passed over 1 run newer than the baseline: judge differs.", "Passed over 1 incomplete run."])
