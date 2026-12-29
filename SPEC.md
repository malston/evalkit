# Spec: evalkit

What evalkit does today, module by module, and the one part planned next. For how to use it, read
[docs/guide.md](docs/guide.md).

## Objective

evalkit is a small, readable Python framework for evaluating LLM systems: datasets of cases, scorers that
grade each output from 0 to 1, and a runner that applies them to every case and reports what changed.

It is for anyone who changes a prompt, a model or a tool and wants to know whether the results got better or
worse. It answers three questions:

1. What did the change make better or worse, and on which cases?
2. How repeatable is each case?
3. Did enough of the run work for its scores to be trusted?

evalkit helps people write and run evals. It does not generate them.

## Constraints

- Python 3.10 or newer (`requires-python = ">=3.10"`). No syntax or standard library feature newer than
  3.10: no `asyncio.TaskGroup`, `asyncio.timeout`, `tomllib`, `ExceptionGroup` or `typing.Self`.
- Standard library only at runtime (`dependencies = []`). Optional extras: `dev = ["pytest>=8"]` and
  `anthropic = ["anthropic>=0.120.0"]` (the default judge client).
- No telemetry. evalkit's only network calls are the judge's, to the model you configure; a task makes the
  calls you write in it. Results stay on disk where the run happened.

## Commands

```
pip install -e '.[dev]'                     # add ,anthropic for the default judge client
uv run --extra dev pytest                   # the full suite: no network, no API key

evalkit run SPEC [-e NAME] [--tag T] [--all-tags] [-x T] [--subset S] [--limit N] [--sample N --seed S]
                 [--trials N] [--fail-under NAME[:pass_rate|:mean|:pass@k|:pass^k]=RATE]
                 [--max-error-rate RATE] [--fail-on-regression] [--baseline DIR | --no-baseline]
                 [-o runs] [-j N] [-q]
evalkit compare BASELINE_DIR CANDIDATE_DIR [-o report.md] [--fail-on-regression]
evalkit report RUN_DIR
evalkit list SPEC
```

Exit codes are the contract with CI and do not change meaning:
- `0`: every check passed.
- `1`: a quality check failed: a threshold, a regression with `--fail-on-regression`, the error-rate alarm,
  or every task failed.
- `2`: a setup or usage error, such as bad arguments or a bad eval file. CI must not read it as a quality
  failure.

After Ctrl-C evalkit ends by that signal (SIGINT), which a shell reads as `130`, and a shell script around it stops too.

## Project structure

```
src/evalkit/         the package, one module per part (dataset.py, loaders.py, scorers.py, judge.py, runner.py,
                     trials.py, spec.py, compare.py, report.py, cli.py)
tests/               pytest suite
examples/            runnable example evals on made-up data, with offline modes
exercises/           hands-on exercises: starters, checks and solutions
docs/                why-evalkit.md (the ideas), guide.md (how to use it), how-it-works.html (an
                     interactive page: what a run does and how it is judged),
                     evals-for-agent-skills-principles.md (rules for testing agent skills) and
                     eval-frameworks-principles.md (design questions about evalkit)
runs/                saved runs (gitignored)
```

## Code style

- `from __future__ import annotations` and full type hints.
- A module docstring says what the module is for and why its key design choices were made.
- Frozen dataclasses for the values a run is made of, such as `Example`, `Score` and `ExampleResult`; immutable
  `Dataset`.
- Error messages say what was wrong and how to fix it, and name the file, line, case id or setting.
- Lines up to about 110 characters, matching the current files.
- Names describe what a thing does, not how or when it was built.

## Testing

- The suite runs without network or keys. The examples, in their offline modes, and the exercises run as part
  of it.
- Test first for every change, on real behavior. Model calls are faked, with a working stand-in that returns
  canned answers and errors.
- Tests, fixtures and examples use made-up data only.

---

# What is built

## dataset

`Example(id, input, expected, metadata, tags)`; `Dataset` is an immutable, ordered collection with unique
ids. It does no file I/O. Selection: `tagged(*tags, match="any"|"all")`, `untagged(*tags)`,
`where(**metadata)`, `filter(fn)`, `[a:b]`, `sample(n, seed=0)`, `shuffle(seed=0)`, `split(fraction, seed=0)`;
`match` and `seed` are given by name. Summaries: `tag_counts`, `stats()`. `fingerprint` is a SHA-256 over
the cases, recorded by every run; the text of a value that JSON refuses (see runner) stands in for it.

## loaders

`load_dataset(path, **options)` dispatches on extension (`.json`, `.jsonl`, `.csv`) to `load_json`,
`load_jsonl`, `load_csv`. Options map field names (`input_field`, `expected_field`, `id_field`,
`tags_field`); extra fields become metadata; CSV tags are a comma- or space-separated cell. Bad rows fail
with the file and record or line number; duplicate ids fail. `dataset_from_records`, `save_jsonl`,
`register_loader(ext, fn)`.

## scorers

`Scorer` protocol: `name` and `score(example, output)`, sync or async; optional `names` for
multi-dimensional scorers (one `Score` per name) and `derived_names` for summary scores left out of the case
average; `blocking = False` runs a sync scorer inline. `Score(name, value in [0,1], passed, reason, metadata,
error)`; `passed` defaults to `value >= 1`. `@scorer` turns a function returning a bool, number,
`(value, reason)` or `Score` into a scorer. Built-ins: `ExactMatch`, `RegexMatch` (full match), `OneOf` and
`Contains`, each with `extract=` (for example `json_field("item")`); `JSONMatch`, which checks the raw output;
`AllOf` and `AnyOf`.

## judge

`LLMJudge(dimensions, client=, name="judge", scale=(1,5), samples=1, overall=True, instructions=,
format_input=, format_output=)`. One model call grades every `Dimension(name, description, anchors,
threshold=0.75, weight=1.0)`; reasoning comes before each integer grade; answers are validated strictly; the
graded output is treated as data. Each dimension becomes a score normalized to 0 to 1; the overall score is
the weighted mean and passes only when every dimension passes. `samples=N` grades N times, averages, and
records the spread. Ready-made `CORRECTNESS`, `COMPLETENESS`, `RELEVANCE`, `SAFETY` (safety needs a 5).
Default client `anthropic_judge()`: `claude-opus-5-5`, medium effort, structured output, server-side refusal
fallbacks, no `temperature`. Any function `(system, prompt, schema) -> str`, sync or async, is a client.

No graded text can close its section of the prompt: when the input, the reference answer or the output, as it stands
in the prompt, holds a closing tag of a section (`</`, its name in any letter case, then white space, `/`, `<`, `>`
or the end of the text; white space may stand around the slash), the text stays as it is, every section tag of that
prompt ends in the first of `-2`, `-3` and so on that no text closes a section with, and the prompt opens by saying
so. `evalkit.judge.section_ending(names, *texts)` gives that ending, or `""` when no tag has to change, also for
sections that a subclass of `LLMJudge` adds.

When some samples fail, the dimension scores keep the average of the good samples, the case verdict uses that
value, and each score carries `error` = "k of N judge samples failed: <first error>". The case counts as errored
for the error alarm. When every sample fails, every score is an error with value 0. The default client keeps the
Anthropic SDK's own retries, and evalkit adds none.

## runner

`Runner(task, scorers, concurrency=8, timeout_s=None, retries=0, retry_on=(Exception,), backoff_s=1.0,
pass_example=False, on_result=None, name=None, case_threshold=0.5, required=(), weights=None, trials=1)`. Sync
tasks and blocking scorers run in threads, async ones on the loop, at most `concurrency` at once. Task and
scorer exceptions and timeouts are caught per case and the run continues: a failed task zeroes every score for
that case, a failed scorer zeroes only its own score, and the case verdict uses the usual average. A judge whose
samples partly failed keeps the average of the good samples and records the error (see judge). `FatalTaskError`
is never retried. Results come back in dataset order.

Case verdict: a case passes when its weighted average score meets `case_threshold` and every `required`
scorer passed; derived scores have weight 0 by default. `RunResult` gives `summary()` (mean, pass rate,
scorer errors per score name; task failures count as zeros), `failures(scorer=None)`, `by(key)`,
`by_tag()`, `latency()`, `case_pass_rate`, `case_rule()`, `errored_cases`, `error_rate`, `error_groups()`,
`health(max_error_rate)`, `save(dir)` (`run.json`, `results.jsonl`) and `load(dir, allow_incomplete=False)`. `load`
raises a `ValueError` when the number of results is not the one that `run.json` counts, or when a result has no score for
one of the scorers.

`failures()` with no scorer returns the results whose verdict failed: average below `case_threshold`, a
required scorer failed, or the task errored. `failures(name)` is per scorer. `case_rule()` says "weighted average"
only when the weights set by the user differ across the scores in the average.

A run in which every task failed is unhealthy at any `max_error_rate`, including 1.

`save` writes `results.jsonl`, in dataset order, and then `run.json`. Each file takes the place of an earlier one in
one step, so a kill leaves the old file or the new one, and never a part of one.

A run is incomplete while `evalkit run` still works on it, and when it was interrupted (see spec-cli). Its `run.json` has
`"incomplete": true` and `"planned_trials": N`, no duration and no totals. `load` refuses such a run with a `ValueError`.
With `allow_incomplete=True` it gives the finished trials: `RunResult.incomplete` is true, `planned_trials` is N,
`duration_s` is None and `trials` is the planned number per case. A last line of `results.jsonl` that was cut off is left
out. Any other damage, such as a broken line in the middle or more results than planned, raises as in a whole run. In a
whole run `incomplete` is false and `planned_trials` is None. An incomplete result that is saved again stays incomplete.

A value that can't be written as JSON and read back is saved as text, its `repr()`, and the trial keeps its scores.
Examples are a dict with a tuple as a key, a list that holds itself, very deep nesting, and an object whose `str()`
fails. If `repr()` fails too, the text is a note: `<list that can't be shown as text>`. This holds for the output, the
input, the reference answer, each metadata value of the case, and the reason, the error and each metadata value of a
score. `ExampleResult.saved_as_text`, saved with the trial only when it is not empty, names the places: `output`,
`input`, `expected`, `metadata` or `scores.NAME`. `evalkit run` prints the number of such trials and the places. Reports
show the same text. An object that `str()` can show, such as a date, is saved as that text and gets no mark.

## spec-cli

`Eval(name, dataset, task, scorers, dataset_options, runner_options, thresholds, subsets, max_error_rate=0.05,
description, base_dir, trials=1, run_facts, match_facts)`. Relative dataset paths resolve against `base_dir`, by
default the folder of the file that defines the Eval. Thresholds map a score name, or `name:pass_rate`,
`name:mean`, `name:pass@k` or `name:pass^k`, or `case` with any of these but `mean`, to a minimum from 0 to 1
(any other value is a setup error). Subsets are named tag selections; a bare string in place of a list of tags
is a setup error. `evalkit run` loads evals, selects cases (`--tag`, `--all-tags`, `-x`, `--subset`, `--sample`,
`--limit`, the last two 1 or more; unknown tags fail with the list of known ones), runs, saves to
`runs/<eval>/<run_id>/`, compares with a baseline, writes `report.md`, and exits 0, 1 or 2.

Anything an eval file raises while it loads, `sys.exit()` included, is a setup error in `evalkit run` and `evalkit
list`. Only Ctrl-C passes through. stderr gets the Python traceback without evalkit's own frames, and then one
last line: the eval file, the line in it, the kind of error and its text. evalkit's own errors (`SpecError`,
`DatasetError`) and a missing file or module get one line and no traceback. `load_evals` raises `SpecError`, with
the file's error as its `__cause__`.

`evalkit run` loads the cases, builds the runner, and finds and loads the baseline of every selected eval before any
task runs, so a misspelled option, an unknown tag or a missing dataset file costs nothing. It also means that an
eval can't read a dataset that an earlier eval in the same command writes, and is not compared with a run that the
same command saves. An error in this step starts with `Eval 'NAME': `. One kind keeps its own words: a
`ValueError` or a `FileNotFoundError` from loading the cases or building the runner.

A damaged run that evalkit comes to while it looks for the baseline, a baseline folder that is missing or is no saved
run, and an `--out` in which the eval's folder can't be made or written to, are setup errors of one line, found before
any task runs. When all evals are ready, evalkit makes their folders.

`evalkit run` saves each trial as soon as it is graded:
- Before the first task of an eval, its run folder gets a `run.json` that marks the run as incomplete (see runner). When
  that can't be written, it is a setup error, and no task of that eval is called. The run id has the time of the start.
- Each graded trial adds one line to `results.jsonl`. When that fails, as on a full disk, evalkit says so once and goes
  on. No line is written after half a line, so only the end of the file can ever be cut off.
- At the end, the files are those of `save`, `results.jsonl` in dataset order, without the two marks. Then comes
  `report.md`.
- After Ctrl-C no trial starts, is scored or is tried again. Trials that still run are lost. Python can't stop a thread,
  so evalkit waits for sync tasks and says so. evalkit then writes `report.md` for the finished trials, and one line on
  stderr says how many trials are saved, and where. After a second Ctrl-C both come at once, but the process still ends
  only when the running sync tasks do. Thresholds and the baseline are not checked. Evals of the same command that had
  ended stay whole, and those that had not started have no run folder.
- After a kill, the lines that were written stay.

There is no resume. `Runner` in Python writes no file until `save` is called. A subclass of `Runner` with its own
`arun()` that does not call the original one is saved only at the end of its run.

`evalkit compare` reports on two saved runs, `evalkit report` prints the report on one, and `evalkit list` shows
the evals in a file with their scorers, cases, tags and subsets. When a folder given to `compare` or `report` is no
saved run, or can't be read, they print one line that names the folder and the reason, write no report, and exit 2.
`compare` and `--baseline` also refuse an incomplete run that way. `report` shows one, and exits 0.

## compare-report

Baseline: the newest saved run of the same eval with the same case selection, trial count and named facts (see
run-facts), in which at least one task succeeded and whose error rate is within its limit. When there is none,
evalkit says whether this run becomes one. An incomplete run is never the baseline and never stops the search. The
terminal and the saved `report.md` say how many with the same selection and trial count were passed over, of those newer
than the baseline, or of all when there is none: `Passed over 1 incomplete run.` Comparison matches cases by id: per scorer, a regression passed
before and fails now, an improvement the reverse. When there is a baseline, the report opens with a verdict
(Better, Worse, Mixed, Within noise, No change), or with "Not comparable" and no comparison when the named facts
are not equal. After a verdict comes the error warning when over the limit saved with the run (with the
candidate, in a comparison), per-scorer pass-rate deltas, the case pass rate with its rule, a per-tag table,
regressions, improvements, still failing, and errors grouped by source and message shape. With
`--fail-on-regression`, in `evalkit run` and in `evalkit compare`, the failed checks listed below the verdict
include the regressions and the totals that fell. Warnings cover differing datasets, cases in only one run,
regressions caused by errors, and added or dropped scorers.

"Still failing" lists verdict failures. One line per scorer names each that fails cases the verdict passes, for
example "contains: fails 4 cases that pass overall". A still-failing case where every scorer passed is labelled
"average below threshold". A scorer that fails every case whose task ran is flagged as a possible scorer bug, in
the report on one run and in a comparison; the exit code does not change.

Runs saved by an older evalkit still load: one trial per case, and no saved thresholds, so as a candidate such a
run gets the noise margin on every scorer.

The report on an incomplete run opens with `**Incomplete: 12 of 40 trials finished.**` It gives the pass rates so far,
and no duration.

## trials

- `Eval(trials=N)` / `Runner(trials=N)` / `--trials N`, default 1. Each case runs N times under the same
  concurrency cap; each trial is an `ExampleResult` with a `trial` index. The task is called once per trial
  with the same example. A trial count below 1 is a setup error (exit 2), raised before any task runs.
- Per case: pass rate over trials. Suite: pass@k = 1 - C(n-c, k)/C(n, k) and pass^k = C(c, k)/C(n, k)
  from n trials with c passes, averaged over cases. Thresholds and the summary use `k = n`; the estimator
  functions take any `1 <= k <= n` and `0 <= c <= n`, and any other `k` or `c` raises.
  Both are computed for the case verdict and for each scorer, appear in the summary and report, and can be
  thresholds beside `:pass_rate` and `:mean`: `case:pass@k`, `case:pass^k`, and `NAME:pass@k`,
  `NAME:pass^k` for any scorer. A threshold of `NAME:pass^k` = 1.0 fails the run when any trial of any case
  fails that scorer.
- An incomplete run has no pass@k and no pass^k in its summary and report, since they need every trial.
- The error alarm's unit is one trial of one case. A `FatalTaskError` stops only its own trial.
- A task that writes files of its own decides where they go and can return their paths in its output, which
  `results.jsonl` saves per trial.
- Saved runs from before trials load as one trial per case. `run.json`'s `config` saves the trial count as
  `trials`.
- **Noise margin.** Comparisons count passes per case and scorer. A scorer regresses on a case when it loses
  at least √N of its N trials, and improves when it gains at least √N: 1 trial at N=1, 3 at N=5, 4 at N=10,
  5 at N=20. The test uses whole numbers, `(before - after)² >= N`. A case regresses when any shared scorer
  regresses on it. With N=1 any change counts.
- **Suite check.** The same rule applies to each scorer's passes over all shared cases, out of T = cases × N
  trials: a change of at least √T counts. It is reported only for a scorer with no case that counted in that
  direction, so with N=1 it never adds anything.
- **Scorers that must always pass.** A scorer whose pass-rate or `:pass^k` threshold is 1.0 has no margin: one
  lost trial is a regression, one gained trial an improvement. The suite check has no margin for it either:
  any change in its total counts. `run.json` saves the run's thresholds, including `--fail-under`, and a
  comparison uses the candidate's. A candidate saved without thresholds gets the margin on every scorer. A
  threshold on `case` changes no margin. Thresholds are checked on the run alone, so no comparison result
  ever turns a failed threshold into a pass.
- **Errored trials.** When either run has more than one trial per case, a change that counts as recorded must
  also count, in the same direction, with errored trials (a task error, or an error on that scorer's score) taken
  as passes in both runs. If it does not, it is labelled "errored" ("5/5 to 2/5: 2 trials errored") and is not
  a regression or an improvement. A change too small to count anyway gets no label. This holds per case, for
  the suite check and for scorers that must always pass. When both runs have one trial, an errored case counts
  as failed, and the report warns about it.
- **Headline.** Worse, Better and Mixed come from the changes that count under the rules above, per case or
  from the suite check. For a suite check change, the headline names the scorer and both totals, and says when
  no single case regressed (or improved): "**Worse.** No single case regressed, but across all cases grounded
  fell from 19/20 to 13/20." When pass counts changed but none counted, the headline is "Within noise", and
  only this headline adds that the run still fails its checks when a threshold failed. "No change" means no
  pass count changed.
- `--fail-on-regression` fails on a case regression or a suite check drop, never on a move within noise.
- The "Moved within noise" section lists every case and scorer whose count changed and was not counted,
  largest drop first, with both counts, and the "errored" label where it applies, up to 25 rows, and says
  how many it left out. A suite check change labelled "errored" gets one line there, with both totals and
  the label, unless a case already counted for that scorer in that direction.
- "Still failing" lists cases whose verdict failed on at least one trial and that did not regress, with the
  count of failed trials when N is above 1.
- The automatic baseline must have the same N as the run, as well as the same selection. An explicit
  `--baseline` with a different N runs and the report warns. Pass rates then stand in for counts: a case must
  differ by at least 1/√n and the suite by at least 1/√(cases × n), where n is the smaller N, also tested in
  whole numbers. For a scorer that must always pass, any lower rate is a regression and any higher rate an
  improvement.
- Known limits. Five trials miss many real drops: in a run of four cases, one case that falls from a 95% to a
  50% pass rate is caught about 43% of the time. The margin is per case, so a large suite of very flaky cases
  still gives false alarms. A slow slide across several runs can stay within noise each time; compare with an
  older run through `--baseline` to see it.

Acceptance: estimators match hand-computed values (including c=0, c=n, k=1), and `k > n`, `k < 1`, `c > n`
or `c < 0` raises; a trial count of 0 or -1 exits 2 with no task call made; with N=1 the summary, report,
comparisons and exit code read as for a run without trials, including pass to errored counted as a regression
with its warning;
thresholds on pass^k gate the exit code for the case verdict and for a named scorer; a saved run from before
trials loads as one trial; an unknown threshold statistic, in `thresholds` or `--fail-under`, or an unknown
scorer in `--fail-under`, is a setup error (exit 2).

Acceptance for the noise margin, at N=5 unless it says otherwise: 5/5 to 2/5 is a regression, and 5/5 to 3/5
is in Moved within noise, with a "Within noise" headline and exit 0 under `--fail-on-regression`; in a run of
four cases, all four from 5/5 to 3/5 trip the suite check and exit 1 under that flag, and two from 5/5 to 3/5
do not; 5/5 to 4/5 on a scorer with a 1.0 threshold is a regression in `evalkit run` and in `evalkit compare`;
a failed threshold exits 1 under a "Within noise" headline that says the run still fails its checks; 5/5 to
2/5 with 2 errored trials is labelled errored, and four cases that each lose 2 trials to errors do not trip
the suite check; a candidate saved without thresholds still compares; the automatic baseline skips runs with a
different N; an explicit one warns and compares rates; at N=9, 8/9 to 5/9 is a regression.

More noise margin examples, also at N=5 unless they say otherwise:
- Different N: 8/9 to 10/18 is a regression, since it differs by exactly 1/3. 1/1 to 0/5 with all 5 trials
  errored is labelled errored.
- Same direction: on a scorer with a 1.0 threshold, 3/5 to 2/5 with 3 errored trials is labelled errored, since
  the errored trials taken as passes make it a gain.
- Errored label: 2/5 with 3 errored trials to 5/5 is labelled errored and is not an improvement. 5/5 to 3/5
  with 1 errored trial is in Moved within noise with no label.
- Suite check beside an errored case: in a run of four cases, one from 5/5 to 2/5 with 2 errored trials and
  three from 5/5 to 3/5 with none still trip it.
- Errored suite change: four cases that each go from 5/5 to 3/5 with 2 errored trials give "Within noise" and
  one line for the suite change in Moved within noise, beside the four case lines, with 20/20, 12/20 and the
  errored label.
- Suite check headline: four cases from 5/5 to 3/5 give "Worse", name the scorer with 20/20 and 12/20, and say
  that no single case regressed.
- Scorers that must always pass: 4/5 to 5/5 on a scorer with a 1.0 threshold is an improvement.
- Suite check without a margin: two cases on a scorer with a 1.0 threshold. The first goes from 5/5 to 4/5
  with 1 errored trial. The second is 4/5 in both runs, and its baseline had 1 errored trial. No case
  counts, but the total does, 9/10 to 8/10: "Worse", and exit 1 under `--fail-on-regression`. Without the
  threshold it is "Within noise".
- Whose thresholds: 5/5 to 4/5 is within noise when only the baseline saved a 1.0 threshold for the scorer, and
  a regression when only the candidate did.
- Still failing: a case whose verdict fails 2 of 5 trials in both runs is listed with 2 failed trials.

## run-facts

Runs compare only when what shaped them matches. The caller computes those facts; evalkit stores and compares them.
- `Eval(run_facts=...)` takes a flat mapping of strings to strings, or a function without arguments that returns
  one. `evalkit run` calls the function once for each selected eval, after `Eval.runner()` has returned and before
  the first task of any eval. The other commands never call it.
- `Eval(match_facts=(...))` names the facts that must be equal. `run.json` saves both in `config`, as `run_facts` and
  `match_facts`; an eval without them saves nothing about them.
- Setup errors that name the eval, with no task called: facts that are not such a mapping, with the key; a function
  that raises or calls `sys.exit()`, whatever it raises (only Ctrl-C passes through); `match_facts` that is a bare
  string, or that names a fact which this run lacks.
- Two runs are comparable when, for each name in the new run's `match_facts`, both have the fact and the values are
  equal. A run without `match_facts` is comparable with any. For `evalkit compare` the new run is the candidate, and
  its saved `match_facts` count.
- The automatic baseline is the newest comparable run of those that qualify otherwise. The report and the terminal
  say how many runs newer than it were passed over only because of their facts, and why: which named facts differ or
  are missing, or that a run saved none. Without any comparable run, evalkit goes on as without an earlier run, and
  gives the same line. The exit code does not change, with `--fail-on-regression` too. The line is only in the
  terminal and in the saved `report.md`: `evalkit report` and `evalkit compare` leave it out.
- When `--baseline` or `evalkit compare` pairs runs that are not comparable, the report opens with "Not comparable" and
  lists each named fact that differs or is missing, with both values. It gives no verdict, no score differences and no
  lists of regressions, improvements or moves within noise. After that it has the new run's own results, as in a
  report on one run. `evalkit run` says it in the terminal too, and `render_comparison()` in Python. Failed
  thresholds and the error alarm still decide the exit code.
- With `--fail-on-regression` that is a setup error (exit 2). `evalkit run` raises it before the first task of any
  eval, and `evalkit compare` prints or saves its report first.
- In runs that are comparable, facts that differ, or that only one of them has, show under "What changed since the
  baseline", with both values in full.
- `match_facts` should name everything that grades the output: judge model and settings, a hash of the rubric, a hash
  of the scorer code, and the evalkit version, or the commit when evalkit is installed from GitHub. evalkit cannot tell
  when one is missing. Facts are taken before the first trial, so a model that the task reports only while running
  cannot be one: have the task ask for a named model, and record that name.
- Datasets that differ are a warning and do not make runs incomparable. The dataset fingerprint covers the cases only,
  never the scorers or the judge.
- evalkit stores fact values as given and never opens or reads anything they name. It saves and prints them in full,
  so a fact must not hold a secret.
- Runs saved by an older evalkit have no facts. They load and compare, and are never the automatic baseline when
  `match_facts` is set.

Acceptance: facts from a mapping and from a function both save to `run.json`, and the function is called
once per run; a run whose named facts differ is skipped with the count and reason in the report; a
differing unnamed fact shows under "What changed"; a run without facts is skipped when `match_facts` is set;
a fact value that is a path is never opened; an explicit baseline with a different or missing named fact gives
"Not comparable" with both values, in `evalkit run` and in `evalkit compare`, and exits 2 under
`--fail-on-regression`, with no task call made by `evalkit run`; that report shows the new run's own results
and no regressions, improvements or Moved within noise lists, and `evalkit compare` prints it before it
exits 2.

## exercises

Three hands-on exercises for people new to evalkit. Each has a starter file, a check for a
finished answer, and a worked solution. They need no network and no API key. The suite runs the checks against the
solutions.

---

# Planned next, not built

## Judge calibration

Measures how often the LLM judge agrees with labels given by a person.

- **Scoring existing outputs.** A dataset whose records already hold an `output` is scored with no task call; the
  results save, load and report like any run. A record with no `output` is a setup error that names the record.
- `evalkit calibrate SPEC -e NAME --labels FILE` loads a JSONL file (`id`, `input`, `output`, `reference`,
  and pass or fail per judge dimension) and scores it with the eval's judge.
- Below the minimum label count (a setting, default 50), per dimension it prints "insufficient labels
  (n=...)", the label count and the agreement rate, then every disagreement case by case: id, dimension,
  label, judge verdict and the judge's reason. Nothing that implies trust is printed or saved: no kappa, no
  false-pass or false-fail rate, no confusion table.
- At or above the minimum it also prints Cohen's kappa on pass/fail, the false-pass rate, the false-fail rate
  and a confusion table. Kappa that is undefined (for example when every label is a pass) is reported as
  undefined, not as a number.
- The result is saved without case content: per dimension, the label count, the agreement rate, the
  "insufficient labels" marker below the minimum or, at or above it, kappa, both false rates and the
  confusion table, and, per disagreement, id, dimension, label and judge verdict. The judge's reasons
  are printed, never saved. The result is keyed to the judge model plus a hash of the rubric and system
  prompt.
- A label naming a dimension the judge lacks is a setup error.

Acceptance: agreement, kappa, false rates and the confusion table match hand-computed values on
synthetic sets, including all-agree, all-pass labels (kappa undefined) and imbalanced labels; with 49 labels
the output and the saved result say "insufficient labels (n=49)" and hold the label count, agreement and
every disagreement, and no kappa, false rate or confusion table; the output gives each disagreement's judge
reason and the saved result does not; with 50 labels they also hold kappa, both false rates and the
confusion table; the saved result holds no case content and changes key when the rubric or model changes;
a label for an unknown dimension exits 2.

---

## Out of scope

- Generating evals or test cases.
- Fetching cases from other systems. evalkit reads files.
- Sampling live traffic, or judging it online.
- A shared page on which a team reviews and labels outputs.
- Isolating a task that runs code or shell commands. A task runs with the rights of the user.
- Attacking an app to test its security.
- Showing many models side by side. `evalkit compare` compares two runs.
- Simulating the user in a conversation.

For tools that do some of this, see [When to use another tool](docs/why-evalkit.md#when-to-use-another-tool).
