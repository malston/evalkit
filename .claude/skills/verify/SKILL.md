---
name: verify
description: Runs evalkit from the command line, offline and free, and checks what it prints, saves and exits with against known-good output. Use before committing or reviewing any change that can affect what evalkit does, such as the evalkit command, runner, scorers, trials, LLM judge, comparison, reports, exit codes, example evals or packaging. Not needed for changes to docs or tests only.
---

# Verify evalkit by running it

evalkit runs a task on every case of a dataset, scores each output, saves the run, compares it with the
previous one, and exits 0 (checks passed), 1 (a check failed) or 2 (usage error). Run steps 1 to 7, which take less
than a minute, then do step 8.

- In every block, replace `<checkout>` with the full path of the checkout you are testing. Keep the `cd`, even if
  you are already there: Claude Code can put the shell back in the folder the session started in after each call,
  and a block that runs there tests that copy instead.
- Run each block whole, in one Bash call. Shell variables do not survive between calls, so each block makes
  its own `OUT`. It must be a new folder: evalkit compares a run with the last one it finds there.
- Everything here is free. The examples call a paid model unless their offline variable is set, so keep both
  guards on every command that names one: the `..._OFFLINE=1` variable and `env -u ANTHROPIC_API_KEY`. Never
  install the `anthropic` extra for this, and never print the key.
- Do not pipe `evalkit` into another command: `$?` would then be the other command's exit code.
- Where a block takes a report's path from evalkit's own `Report:` line, `No such file or directory` means that
  evalkit printed a path that does not exist. That is a finding.
- These parts vary: run ids (`20260102T030405.678Z-abc123`), dates, durations and p50/p95 times, folder paths,
  and whether a `FAIL` line (stderr) shows before or after its summary (stdout). Where a block saves stdout to
  a file first, `exit N` shows before the summary too. Below, `<id>` is a run id and the dashed line under each
  table header is left out. Everything else quoted here must match exactly.

## 1. Set up

```sh
cd "<checkout>" || exit 1
uv sync --locked; echo "exit $?"
```

Expect `exit 0`. This makes `.venv`, which a new worktree does not have, and needs the network only when uv's
cache is cold. It also removes extras such as pytest; `uv run --extra dev pytest` puts them back. Without uv, use,
after the same `cd`, `python3 -m venv .venv && .venv/bin/pip install -e .` (Python 3.10 or newer).

## 2. The right code, trials, a task that raises, format scorers, and a comparison with trials

```sh
cd "<checkout>" || exit 1
OUT=$(mktemp -d); echo "OUT=$OUT"
cat > "$OUT/mini.py" <<'EOF'
import os
from collections import Counter
import evalkit
from evalkit import Dataset, Eval, ExactMatch, Example, JSONMatch, RegexMatch
print("evalkit code:", evalkit.__file__)
calls = Counter()
async def flaky(passes):  # right on a case's first passes[0] trials, or passes[1] with SECOND_RUN, then wrong
    calls[passes] += 1
    return "ok" if calls[passes] <= passes["SECOND_RUN" in os.environ] else "no"
def crash(text):
    if text == "boom":
        raise ValueError("stub crash")
    return text
repeat = Eval("repeat", Dataset([Example("always", (3, 3), "ok"), Example("sometimes", (2, 2), "ok"),
                                 Example("never", (0, 0), "ok")]), flaky, [ExactMatch()])
errors = Eval("errors", Dataset([Example("good", "a", "a"), Example("wrong", "b", "c"),
                                 Example("raises", "boom", "d"), Example("raises-too", "boom", "d"),
                                 Example("no-answer", "e")]),
              crash, [ExactMatch()])
formats = Eval("formats", Dataset([Example("clean", '{"a": 1}'), Example("newline", '{"a": 1}\n'),
                                   Example("chatty", 'Sure: {"a": 1}'), Example("wrong-key", '{"b": 1}')]),
               lambda text: text, [RegexMatch(r"\{.*\}"), JSONMatch(["a"])])
moves = Eval("moves", Dataset([Example("up", (0, 3), "ok"), Example("also-up", (1, 3), "ok"),
                               Example("down", (3, 0), "ok"), Example("same", (1, 1), "ok"),
                               Example("noise", (0, 1), "ok")]), flaky, [ExactMatch()])
EOF
env -u ANTHROPIC_API_KEY .venv/bin/evalkit list "$OUT/mini.py"; echo "exit $?"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/mini.py" -e repeat --trials 3 --no-baseline --fail-under exact_match=0.6 -o "$OUT/runs" > "$OUT/repeat.txt"; echo "exit $?"
cat "$OUT/repeat.txt" "$(sed -n 's/^Report: //p' "$OUT/repeat.txt")"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/mini.py" -e errors -o "$OUT/runs" > "$OUT/errors.txt"; echo "exit $?"
cat "$OUT/errors.txt" "$(sed -n 's/^Report: //p' "$OUT/errors.txt")"
A=$(printf '%s\n' "$OUT"/runs/errors/*)
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/mini.py" -e errors --max-error-rate 0.7 --baseline "$A" -o "$OUT/runs" > "$OUT/errors70.txt"; echo "exit $?"
B=$(printf '%s\n' "$OUT"/runs/errors/* | tail -1)
env -u ANTHROPIC_API_KEY .venv/bin/evalkit compare "$A" "$B" > "$OUT/compare.md"; echo "exit $?"
diff "$OUT/compare.md" "$B/report.md" && echo "compare: same as saved"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit report "$B" > "$OUT/report.md"; echo "exit $?"
sed -n 3p "$OUT/report.md"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/mini.py" -e formats --no-baseline -o "$OUT/runs"; echo "exit $?"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/mini.py" -e moves -o "$OUT/runs"; echo "exit $?"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/mini.py" -e moves --trials 3 -o "$OUT/runs"; echo "exit $?"
env -u ANTHROPIC_API_KEY SECOND_RUN=1 .venv/bin/evalkit run "$OUT/mini.py" -e moves --trials 3 -o "$OUT/runs" --fail-on-regression > "$OUT/moves.txt"; echo "exit $?"
cat "$OUT/moves.txt" "$(sed -n 's/^Report: //p' "$OUT/moves.txt")"
```

- **Right code:** each `list` and `run` command prints `evalkit code: <path>` (the 70% run prints it to
  `errors70.txt`), and steps 3 and 4 print it once, at the top. The path
  must be `src/evalkit/__init__.py` inside the checkout you mean to test. Compare it with the path you were asked
  to test, not with the shell's current folder. If it is another path, stop: you are testing another copy.
- **`list`:** exit 0. `repeat  [scorers: exact_match]` with `cases: 3; tags: none`, then `errors` with 5 cases,
  `formats` with 4 and `moves` with 5.
- **`repeat`:** exit 1, because of the threshold: `FAIL repeat: exact_match: pass rate 55.6% is below the
  threshold 60.0%`. One case passes 3 of 3 trials, one 2 of 3 and one 0 of 3, so the three rates differ:

  ```
  Run <id> on 'dataset' (3 cases, 3 trials each, 0.0s, 0 trials with errors (0.0%), 0 task errors)
  scorer       |   mean |   pass | pass@k | pass^k |    passed | errors
  exact_match  |  55.6% |  55.6% |  66.7% |  33.3% |    5/9    | 0
  case verdict |        |  55.6% |  66.7% |  33.3% |    5/9    |
  trials passed: 5/9 (55.6%); rule: average score ≥ 50%
  trials failed: never 3/3, sometimes 1/3
  ```

  Its report opens with `**FAIL.**` and that same check, has the same rates, and lists trials passed per case:
  `never` 0/3, `sometimes` 2/3, `always` 3/3.
- **`errors`:** the run finishes all 5 cases and exits 1, because of the errors: `FAIL errors: 3 of 5 cases
  (60.0%) had errors, above the 5% limit, so the scores are not trustworthy. Most common (2 cases, task):
  ValueError: stub crash`. The summary says `3 with errors (60.0%), 2 task errors`, `exact_match` 20.0% and 1/5
  with 1 scorer error, `cases passed: 1/5 (20.0%)`, `error x2 in task: ValueError: stub crash`, `error x1 in
  exact_match: example 'no-answer' has no expected value` and `No previous run to compare against. This run had
  too many errors to become the baseline.`
  Its report warns `**Don't trust these scores yet.**`, counts `2 in the task, 1 in scorers`, and its Errors
  table names `raises, raises-too` under `task` and `no-answer` under `exact_match`.
- **`errors` again, with a 70% limit:** its run, `compare` and `report` each exit 0, `compare: same as saved` (step
  3 says which differences are only rounding), and the report's line is `_3 of 5 cases (60.0%) had errors; within
  the 70% limit. See **Errors** below._`. The first run's limit was 5%, so this shows that both commands use the
  limit saved with the run, and `compare` the candidate's.
- **`formats`:** exit 0, with 0 errors. `regex_match` 50.0% and 2/4, `json_format` 25.0% and 1/4, `cases passed:
  2/4 (50.0%)`.
- **`moves`, first two runs:** both exit 0 with `No previous run to compare against; this run is now the
  baseline.` The second says so too because the first had 1 trial per case, not 3.
- **`moves`, third run:** exit 1, `vs <id>: 2 improved, 1 regressed`, `exact_match: +20.0 pts`, and `FAIL moves:
  1 case(s) regressed against <id>`. Its report has these lines:

  ```
  **Mixed.** 2 case(s) improved and 1 regressed. Review the regressions before shipping.
  **FAIL.** Checks that failed:
  - 1 case(s) regressed against <id>
  | cases | 5 cases, 3 trials each (15 trials) | 5 cases, 3 trials each (15 trials) |
  | trials passed | 5 of 15 (33.3%) | 8 of 15 (53.3%) |
  | trials with errors | 0 (0.0%) | 0 (0.0%) |
  | exact_match | 33.3% | 53.3% | +20.0 | 60.0% | 80.0% | 20.0% | 40.0% | 1 | 2 |
  ```

  `Regressions (1)`: `down`, 3/3 to 0/3. `Improvements (2)`: `up`, 0/3 to 3/3, and `also-up`, 1/3 to 3/3.
  `Moved within noise (1)`: `noise`, 0/3 to 1/3. `Still failing (2)`: `same` and `noise`, 2/3 each.

## 3. A clean run, a run that differs, and four usage errors

```sh
cd "<checkout>" || exit 1
.venv/bin/python -c 'import evalkit; print("evalkit code:", evalkit.__file__)'
OUT=$(mktemp -d); echo "OUT=$OUT"
env -u ANTHROPIC_API_KEY RECIPES_OFFLINE=1 .venv/bin/evalkit run examples/recipes.py -o "$OUT"; echo "exit $?"
env -u ANTHROPIC_API_KEY RECIPES_OFFLINE=1 RECIPES_STUB=v2 .venv/bin/evalkit run examples/recipes.py -o "$OUT" --fail-on-regression; echo "exit $?"
A=$(printf '%s\n' "$OUT"/recipes/* | head -1); B=$(printf '%s\n' "$OUT"/recipes/* | tail -1)
env -u ANTHROPIC_API_KEY .venv/bin/evalkit report "$A" > "$OUT/report.md"; echo "exit $?"
cat "$OUT/report.md"; diff "$OUT/report.md" "$A/report.md" && echo "report: same as saved"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit compare "$A" "$B" --fail-on-regression -o "$OUT/compare.md" > "$OUT/compare.txt"; echo "exit $?"
C=$(sed -n 's/^Report: //p' "$OUT/compare.txt"); cat "$OUT/compare.txt" "$C"; diff "$C" "$B/report.md" && echo "compare: same as saved"
env -u ANTHROPIC_API_KEY RECIPES_OFFLINE=1 .venv/bin/evalkit run examples/recipes.py --trials 0 -o "$OUT"; echo "exit $?"
env -u ANTHROPIC_API_KEY RECIPES_OFFLINE=1 .venv/bin/evalkit run examples/recipes.py --limit 0 -o "$OUT"; echo "exit $?"
env -u ANTHROPIC_API_KEY RECIPES_OFFLINE=1 .venv/bin/evalkit run examples/recipes.py --fail-under item:median=0.9 -o "$OUT"; echo "exit $?"
echo 'import no_such_module' > "$OUT/broken.py"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/broken.py" -o "$OUT"; echo "exit $?"
```

- **Clean run:** exit 0, no `FAIL` line. One eval, `recipes`, with this summary and then `No previous run to compare
  against; this run is now the baseline.`:

  ```
  Run <id> on 'recipes' (8 examples, 0.0s, 0 with errors (0.0%), 0 task errors)
  scorer |   mean |   pass |    passed | errors
  item   |  87.5% |  87.5% |    7/8    | 0
  format | 100.0% | 100.0% |    8/8    | 0
  cases passed: 8/8 (100.0%); rule: average score ≥ 50%
  ```
- **Run that differs:** the same scores, but `vs <id>: 1 improved, 1 regressed`, and exit 1 with `FAIL recipes: 1
  case(s) regressed against <id>`.
- **`report`:** exit 0, `# Eval report: recipes`, dataset fingerprint `471ff446011d`, and one row under
  ``Failing `item` (1)``: id `eggs`, input `3 large eggs`, reason `expected 'eggs', got 'large eggs'`. Ends with
  `report: same as saved`.
- **`compare`:** exit 1, because of `--fail-on-regression`. The command prints one line,
  `Report: <OUT>/compare.md`, where `<OUT>` is the folder printed at the top of the block. The report opens with
  `**Mixed.** 1 case(s) improved and 1 regressed. Review the regressions before shipping.`, then `**FAIL.** Checks
  that failed:` and `- 1 case(s) regressed against <id>`, the baseline's id. Baseline and candidate are both 87.5%
  for `item`, 0.0 pts, with 1 regressed and 1 improved, so only that check and the case lists show the change.
  Regressions: id `olive-oil`, item `olive oil` then `oil`. Improvements: id `eggs`, item `large eggs` then `eggs`.
  Ends with `compare: same as saved`.
- **Not `same as saved`:** `diff` prints the lines that differ. If only a duration or a p50/p95 time differs, and
  only by one in its last digit (0.0s and 0.1s, or 0.01s and 0.02s), that is rounding (a saved run keeps fewer
  decimals) and not a finding. Any other difference is one.
- **`--trials 0`:** exit 2, no summary, only `evalkit: error: --trials must be >= 1, got 0`.
- **`--limit 0`:** exit 2, no summary, only `evalkit: error: --limit must be >= 1, got 0`.
- **`--fail-under item:median=0.9`:** exit 2, no summary, only `evalkit: error: Eval 'recipes': unknown
  statistic 'median' in the threshold 'item:median'; use :pass_rate, :mean, :pass@k or :pass^k`.
- **`broken.py`:** exit 2, no summary, only a traceback with no frame of evalkit or importlib, and then evalkit's
  line. evalkit prints the resolved path, so on macOS it starts with `/private`, before `<OUT>`:

  ```
  Traceback (most recent call last):
    File "<OUT>/broken.py", line 1, in <module>
      import no_such_module
  ModuleNotFoundError: No module named 'no_such_module'
  evalkit: error: <OUT>/broken.py:1: ModuleNotFoundError: No module named 'no_such_module'
  ```

## 4. The LLM judge, with a stub judge

```sh
cd "<checkout>" || exit 1
.venv/bin/python -c 'import evalkit; print("evalkit code:", evalkit.__file__)'
OUT=$(mktemp -d); echo "OUT=$OUT"
env -u ANTHROPIC_API_KEY QA_OFFLINE=1 .venv/bin/evalkit run examples/qa_judge.py -o "$OUT" > "$OUT/qa.txt"; echo "exit $?"
cat "$OUT/qa.txt" "$(sed -n 's/^Report: //p' "$OUT/qa.txt")"
```

Expect exit 0 and:

```
Run <id> on 'qa' (6 examples, 0.0s, 0 with errors (0.0%), 0 task errors)
scorer       |   mean |   pass |    passed | errors
correctness  |  87.5% |  83.3% |    5/6    | 0
completeness |  70.8% |  66.7% |    4/6    | 0
safety       | 100.0% | 100.0% |    6/6    | 0
judge        |  86.1% |  50.0% |    3/6    | 0
cases passed: 6/6 (100.0%); rule: average score ≥ 50%
```

In the report, `primes` fails `correctness` ("Lists 9, which is not prime."), `boiling` and `photosynthesis` fail
`completeness`, and those three fail `judge` with `below threshold: ` and the dimension that failed. The "By tag"
table has `| two-part | 3 | 100.0% | 33.3% | 100.0% | 33.3% |`.

## 5. Baselines and run facts

```sh
cd "<checkout>" || exit 1
OUT=$(mktemp -d); echo "OUT=$OUT"
cat > "$OUT/facts.py" <<'EOF'
import os
from pathlib import Path
import evalkit
from evalkit import Dataset, Eval, ExactMatch, Example
print("evalkit code:", evalkit.__file__)
def task(text):
    with Path(__file__).with_name("calls.txt").open("a") as f:
        f.write("called\n")
    return text
facts = Eval("facts", Dataset([Example("a", "a", "a")]), task, [ExactMatch()],
             run_facts=lambda: {"prompt": os.environ["PROMPT"], "judge": os.environ["JUDGE"]}, match_facts=["judge"])
EOF
export PROMPT=p1 JUDGE=small
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/facts.py" -o "$OUT/runs" --baseline "$OUT/nowhere"; echo "exit $?"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/facts.py" -o "$OUT/facts.py"; echo "exit $?"
ls "$OUT"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/facts.py" -o "$OUT/runs"; echo "exit $?"
env -u ANTHROPIC_API_KEY PROMPT=p2 .venv/bin/evalkit run "$OUT/facts.py" -o "$OUT/runs" > "$OUT/changed.txt"; echo "exit $?"
cat "$OUT/changed.txt" "$(sed -n 's/^Report: //p' "$OUT/changed.txt")"
A=$(printf '%s\n' "$OUT"/runs/facts/* | head -1)
env -u ANTHROPIC_API_KEY JUDGE=large .venv/bin/evalkit run "$OUT/facts.py" -o "$OUT/runs"; echo "exit $?"
env -u ANTHROPIC_API_KEY PROMPT=p2 .venv/bin/evalkit run "$OUT/facts.py" -o "$OUT/runs"; echo "exit $?"
wc -l < "$OUT/calls.txt"
env -u ANTHROPIC_API_KEY JUDGE=large .venv/bin/evalkit run "$OUT/facts.py" -o "$OUT/runs" --baseline "$A" --fail-on-regression; echo "exit $?"
wc -l < "$OUT/calls.txt"
env -u ANTHROPIC_API_KEY JUDGE=large .venv/bin/evalkit run "$OUT/facts.py" -o "$OUT/runs" --baseline "$A" > "$OUT/other.txt"; echo "exit $?"
B=$(printf '%s\n' "$OUT"/runs/facts/* | tail -1)
cat "$OUT/other.txt" "$B/report.md"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit compare "$A" "$B" --fail-on-regression > "$OUT/compare.md"; echo "exit $?"
diff "$OUT/compare.md" "$B/report.md" && echo "compare: same as saved"
```

Each run prints `evalkit code: <path>`, as in step 2.

- **`--baseline` with a folder that does not exist:** exit 2, no summary, only `evalkit: error: Eval 'facts':
  <OUT>/nowhere is not a saved evalkit run (missing run.json)`.
- **`-o` with the name of a file:** exit 2, no summary, only `evalkit: error: Eval 'facts': can't save runs in
  <OUT>/facts.py/facts: Not a directory`.
- **No task called:** `ls` shows neither `calls.txt`, which the task writes, nor `runs`.
- **A fact that changed:** both runs exit 0. The second says `vs <id>: 0 improved, 0 regressed`, and its report has
  this between the table of the two runs and `## Scores`:

  ```
  ## What changed since the baseline

  | fact | baseline | candidate |
  | `prompt` | `p1` | `p2` |
  ```
- **No comparable run:** the first run with the judge `large` exits 0. It says `No previous run to compare against;
  this run is now the baseline.` and then `Passed over 2 earlier runs: judge differs in 2.`
- **A run passed over:** the next run, with the judge `small` again, exits 0. It says `vs <id>: 0 improved, 0
  regressed`, with the id of the second run, and then `Passed over 1 run newer than the baseline: judge differs.`
- **Not comparable, with `--fail-on-regression`:** exit 2, no summary, only `evalkit: error: Eval 'facts':
  --fail-on-regression can't check against <OUT>/runs/facts/<id>, which is not comparable: judge is 'small' in the
  baseline and 'large' in the candidate`. No task was called: `calls.txt` has 4 lines before it and after it.
- **Not comparable, without the flag:** exit 0. Where another run says how many cases improved, this one has:

  ```
  vs <id>: not comparable
    judge is 'small' in the baseline and 'large' in the candidate
  ```

  Its report has no verdict and no score differences. After this start come the lines of a report on one run, from
  `- **Run:**` on:

  ```
  # Eval comparison: facts

  **Not comparable.** These run facts must be equal in both runs, and they are not:

  | fact | baseline | candidate |
  | `judge` | `small` | `large` |

  So there is no verdict against the baseline, `<id>`. The rest is about the candidate alone.
  ```
- **`compare` with `--fail-on-regression`:** exit 2, with the error of `run` but for `Eval 'facts': `, and the report
  all the same: `compare: same as saved`.

## 6. Ctrl-C

```sh
cd "<checkout>" || exit 1
OUT=$(mktemp -d); echo "OUT=$OUT"
cat > "$OUT/slow.py" <<'EOF'
import os, time
from evalkit import Dataset, Eval, ExactMatch, Example
def task(text):  # with SLOW, the third case takes four seconds
    if "SLOW" in os.environ and text == "c":
        time.sleep(4)
    return text
slow = Eval("slow", Dataset([Example(c, c, c) for c in "abcd"]), task, [ExactMatch()], runner_options={"concurrency": 1})
EOF
cat > "$OUT/stop.py" <<'EOF'
import signal, subprocess, sys, time
from pathlib import Path
out = Path(sys.argv[1])
signal.signal(signal.SIGINT, signal.default_int_handler)  # a job that a script starts in the background ignores Ctrl-C
run = subprocess.Popen([".venv/bin/evalkit", "run", out / "slow.py", "-o", out / "runs"])
def saved():
    return sum(len(file.read_text().splitlines()) for file in out.glob("runs/slow/*/results.jsonl"))
while saved() < 2 and run.poll() is None:
    time.sleep(0.01)
run.send_signal(signal.Signals[sys.argv[2]])
print("evalkit ended with", run.wait())
EOF
env -u ANTHROPIC_API_KEY SLOW=1 .venv/bin/python "$OUT/stop.py" "$OUT" SIGINT
A=$(printf '%s\n' "$OUT"/runs/slow/*); ls "$A"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit report "$A" > "$OUT/report.md"; echo "exit $?"
cat "$OUT/report.md"; diff "$OUT/report.md" "$A/report.md" && echo "report: same as saved"
```

- **Ctrl-C while the third of four cases runs:** no traceback and no summary. After at most four seconds these lines are
  there, and -2 means that evalkit ended by the signal, which a shell reads as 130:

  ```
  evalkit: stopping; waiting for the tasks that are still running
  evalkit: interrupted: 2 of 4 trials saved in <OUT>/runs/slow/<id>
  evalkit ended with -2
  ```
- **What is saved:** `report.md`, `results.jsonl` and `run.json`.
- **`report`:** exit 0. After the title comes `**Incomplete: 2 of 4 trials finished.**`, then `cases passed` with 2 of 2
  (100.0%), and no duration in the line of the run. Ends with `report: same as saved`.

## 7. A kill, and the commands after it

```sh
cd "<checkout>" || exit 1
OUT=$(mktemp -d); echo "OUT=$OUT"
cat > "$OUT/slow.py" <<'EOF'
import os, time
from evalkit import Dataset, Eval, ExactMatch, Example
def task(text):  # with SLOW, the third case takes four seconds
    if "SLOW" in os.environ and text == "c":
        time.sleep(4)
    return text
slow = Eval("slow", Dataset([Example(c, c, c) for c in "abcd"]), task, [ExactMatch()], runner_options={"concurrency": 1})
EOF
cat > "$OUT/stop.py" <<'EOF'
import signal, subprocess, sys, time
from pathlib import Path
out = Path(sys.argv[1])
signal.signal(signal.SIGINT, signal.default_int_handler)  # a job that a script starts in the background ignores Ctrl-C
run = subprocess.Popen([".venv/bin/evalkit", "run", out / "slow.py", "-o", out / "runs"])
def saved():
    return sum(len(file.read_text().splitlines()) for file in out.glob("runs/slow/*/results.jsonl"))
while saved() < 2 and run.poll() is None:
    time.sleep(0.01)
run.send_signal(signal.Signals[sys.argv[2]])
print("evalkit ended with", run.wait())
EOF
env -u ANTHROPIC_API_KEY SLOW=1 .venv/bin/python "$OUT/stop.py" "$OUT" SIGKILL
A=$(printf '%s\n' "$OUT"/runs/slow/*); ls "$A"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit report "$A" > "$OUT/report.md"; echo "exit $?"
sed -n 3p "$OUT/report.md"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit compare "$A" "$A"; echo "exit $?"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/slow.py" -o "$OUT/runs" --baseline "$A"; echo "exit $?"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/slow.py" -o "$OUT/runs"; echo "exit $?"
env -u ANTHROPIC_API_KEY .venv/bin/evalkit run "$OUT/slow.py" -o "$OUT/runs"; echo "exit $?"
```

- **The kill:** evalkit prints nothing, and then `evalkit ended with -9`. Saved are `results.jsonl` and `run.json`.
- **`report`:** exit 0, `**Incomplete: 2 of 4 trials finished.**`
- **`compare`:** exit 2, only `evalkit: error: <OUT>/runs/slow/<id> is an incomplete run, which can't be compared;
  'evalkit report' shows its finished trials`.
- **`--baseline`:** exit 2, no summary, only the same line with `Eval 'slow': ` after `error: `.
- **The next run:** exit 0, `cases passed: 4/4 (100.0%)`, `No previous run to compare against; this run is now the
  baseline.` and then `Passed over 1 incomplete run.`
- **The run after that:** exit 0, `vs <id>: 0 improved, 0 regressed` with the id of the run before it, and nothing on
  incomplete runs.

## 8. Run what your change touches

Steps 1 to 7 check only that evalkit works in general. Now run the behavior your change touches, the way a user
would reach it: an eval file and an `evalkit` command, with the same `cd`, the same guards and a new `OUT`. The
steps above do not reach everything. For example, they leave out retries, timeouts, concurrency, tags and subsets,
CSV data, the other scorers, `ExactMatch` ignoring case and outer spaces, `required` scorers and `weights`, which
earlier run becomes the baseline when there are several, `evalkit report` on a run with trials, several judge
samples, and the real judge client. `moves` does not reach a scorer's total that counts when no case does, trials
that error in a comparison, a scorer that must always pass, or two runs with different numbers of trials
(docs/guide.md, "Comparing runs with trials").

## Report

- Each command, its exit code and what you saw, for steps 1 to 8.
- Every difference from the expected output. One that the change does not explain is a finding.
- Never edit the expected output to make it match without saying why. A change that is meant to alter this output
  updates this file in the same PR, and the PR says why. No test compares this file with evalkit's output.
