# Using evalkit

How to use evalkit, from a first run to the reference for each part. If evals are new to you,
read [why-evalkit.md](why-evalkit.md) first. The spec ([SPEC.md](../SPEC.md)) holds the exact behavior.

1. [Install](#install)
2. [The shape of an eval](#the-shape-of-an-eval)
3. [A first run in Python](#a-first-run-in-python)
4. [Running an eval with one command](#running-an-eval-with-one-command)
5. [When a case passes](#when-a-case-passes)
6. [Trials](#trials)
7. [When things go wrong](#when-things-go-wrong)
8. [Running subsets with tags](#running-subsets-with-tags)
9. [LLM-as-judge: continuous, multi-dimensional scores](#llm-as-judge-continuous-multi-dimensional-scores)
10. [The parts](#the-parts)
11. [Notes](#notes)
12. [Exercises](#exercises)
13. [Develop](#develop)

## Install

evalkit needs Python 3.10 or newer and uses only the standard library. The optional `anthropic` extra powers the
LLM judge. Install evalkit from GitHub, because the `evalkit` on PyPI is another project:

```
pip install 'evalkit @ git+https://github.com/malston/evalkit'              # the core
pip install 'evalkit[anthropic] @ git+https://github.com/malston/evalkit'   # adds the Anthropic SDK, for the default LLM judge
```

To run the examples and exercises, or to change evalkit, work in a clone:

```
git clone https://github.com/malston/evalkit
cd evalkit
pip install -e '.[dev]'           # adds pytest
```

## The shape of an eval

An eval has three parts: a **dataset** of cases, a **task** (the function you want to test) and one or more
**scorers**. evalkit gives each case to the task, and the output to every scorer. A score is a number from 0
to 1, so an answer that is partly right can get part of the points, and each scorer has its own bar for a
pass. One scorer can also grade several qualities of an answer, each with a score of its own.

## A first run in Python

This runs as pasted, with no API key and no data file:

```python
from evalkit import Dataset, Example, ExactMatch, Runner

ds = Dataset([
    Example("1", "3 eggs", "eggs"),
    Example("2", "2 cups of flour", "flour"),
    Example("3", "olive oil", "olive oil"),
])

def item(line):
    return line.split()[-1]

result = Runner(item, [ExactMatch()]).run(ds)
print(result.format_summary())
```

The summary shows `exact_match` passing 2 of 3 cases: for the olive oil, the task answers "oil".

For your own system, you supply two things: a data file, here `lines.jsonl` with a `line` field, an `item`
field and an `aisle` field, and the task under test, here `my_task`, a function from input to output.

```python
from evalkit import Runner, ExactMatch, RegexMatch, load_dataset, scorer

ds = load_dataset("lines.jsonl", input_field="line", expected_field="item")

@scorer(blocking=False)
def short(example, output):
    ok = len(output) < 20
    return ok, "" if ok else "answer too long"

result = Runner(my_task, [ExactMatch(), RegexMatch(r"[a-z ]+"), short],
                concurrency=16, retries=2, timeout_s=30).run(ds)
print(result.format_summary())
result.failures("exact_match")      # what to look at next
result.by("aisle")                  # per-slice summaries
result.save("runs/")                # runs/<run_id>/run.json + results.jsonl
```

## Running an eval with one command

### Declare an eval

Declare an eval once in a Python file. The dataset (`support_cases.jsonl`) and the task
(`classify_ticket`) are yours:

```python
# evals/support.py
from evalkit import Eval, ExactMatch, RegexMatch

classify = Eval(
    name="support-classify",
    dataset="support_cases.jsonl",               # relative to this file
    task=classify_ticket,                        # sync or async, input -> output
    scorers=[ExactMatch(), RegexMatch(r"billing|bug|other", name="format")],
    thresholds={"format": 1.0},                  # minimum pass rates
    runner_options={"concurrency": 16, "retries": 2, "timeout_s": 30},
)
```

### Run it

`<old>`, `<new>` and `<id>` are the run ids of saved runs:

```
evalkit run evals/support.py            # run every Eval in the file
evalkit run evals/support.py -e support-classify --limit 50
evalkit compare runs/support-classify/<old> runs/support-classify/<new>
evalkit report runs/support-classify/<id>
evalkit list evals/support.py
```

### Run folders and baselines

Each run is saved to `runs/<eval>/<run_id>/` (`run.json`, `results.jsonl`, `report.md`) and is
automatically compared with the newest earlier run of the same eval that has the same selection of cases and
the same number of [trials](#trials) per case (`--baseline DIR` to pick one, `--no-baseline` to skip).
If the eval names [facts that must match](#run-facts), they have to be equal too. evalkit picks and loads the
baseline before the first task runs.

A run that failed a threshold can be that baseline. A run where every task failed, or with errors above its
limit, never is, and says so when there is no earlier run to compare with.

When evalkit comes to a damaged run while it looks for the baseline, it stops before the first task, with exit code 2
and one line that names the run. Either file can be damaged: it can't be read, or `results.jsonl` lacks results. Move
that run's folder away, or use `--no-baseline`.

evalkit saves each trial as soon as it is graded, so a run that you stop with Ctrl-C, or that is killed, keeps the trials
that had finished. After Ctrl-C the last line says how many there are:

```
evalkit: interrupted: 12 of 40 trials saved in runs/support-classify/<id>
```

- Trials that were still running are lost. evalkit has to wait for the ones of a sync task, since Python can't stop a
  thread. After a second Ctrl-C the last line comes at once, but the process still ends only when those tasks do.
- Such a run is **incomplete**, and so is one that is still going. `evalkit report` shows its pass rates so far, without
  pass@k and pass^k. `evalkit compare` and `--baseline` refuse it with exit code 2.
- It is never the automatic baseline. The next run says `Passed over 1 incomplete run.`
- `RunResult.load(folder)` refuses it too. `RunResult.load(folder, allow_incomplete=True)` gives the finished trials, and
  the result has `incomplete` and `planned_trials`.
- evalkit can't resume it: the next run starts again from the first case.

This holds for `evalkit run`. In Python, `Runner` writes no file until you call `save()`.

### Run facts

Scores also move when the grading changes. After a change of the judge's model, a comparison with yesterday's run
says something about the judge and nothing about your system. evalkit can't see such a change, so an eval can
record what shaped a run, its **run facts**, and name the ones that must be equal in two runs:

```python
import hashlib
from evalkit import CORRECTNESS, Eval, LLMJudge, anthropic_judge

JUDGE = "claude-opus-5-5"
RUBRIC = "Replies to customer support tickets."
judge = LLMJudge([CORRECTNESS], instructions=RUBRIC, client=anthropic_judge(model=JUDGE))

support = Eval(name="support-replies", dataset="tickets.jsonl", task=reply_to_ticket, scorers=[judge],
               run_facts={"judge": JUDGE,
                          "rubric": hashlib.sha256(f"{CORRECTNESS} {RUBRIC}".encode()).hexdigest(),
                          "prompt": "v7"},
               match_facts=["judge", "rubric"])
```

Runs with another judge or another rubric are now **not comparable** with this one:

- The automatic baseline is the newest run whose named facts are equal. The report and the terminal say how many
  runs were passed over, and why:
  `Passed over 2 runs newer than the baseline: judge differs in 1, 1 saved no run facts.`
- When no earlier run is left, `--fail-on-regression` has nothing to check: the first run after a change of the judge
  can exit with 0 even if the answers got worse. Set a minimum too, with `thresholds=` or `--fail-under`.
- If you pick a run that is not comparable with `--baseline`, or give it to `evalkit compare`, the report opens with
  **Not comparable** and both values of each fact, and gives no verdict. The rest of it is about the new run alone,
  and its other checks still decide the exit code. With `--fail-on-regression` that is a setup error, exit code 2,
  and `evalkit run` stops before the first task.

The prompt is what you want to test, so it is not in `match_facts`. The report only shows that it changed.

Name everything that grades the output in `match_facts`:

- the judge's model and its settings;
- a hash of the rubric, and one of your scorers' code;
- evalkit's version, or the commit when you install evalkit from GitHub. The version text can stay the same from
  one commit to the next.

evalkit can't tell when one is missing. The dataset's fingerprint does not help here: it covers the cases only, never
the scorers or the judge. When the fingerprints of two runs differ, the report warns, and still compares them.

`run_facts` takes a mapping of strings to strings, or a function that returns one. `evalkit run` calls the function
once, before the first task, so a model that your task learns only while it runs can't be a fact: ask for a model by
name, and record that name. evalkit saves the values in `run.json` as they are, and never opens a file that one of
them names. It also prints them in full, so never put a secret in a fact.

### The report

When there is a baseline, the report opens with a verdict (Better / Worse / Mixed / Within noise / No change), or
with **Not comparable** when [facts that must match](#run-facts) don't. After a verdict come the pass-rate deltas
per scorer, then the exact cases that **regressed** on a scorer (passed before, fail now) or **improved**, with
inputs, both outputs, and the scorer's reason. Pass rates can hide movement: a change that fixes one case and breaks
another shows 0.0 pts but is reported as Mixed with both cases listed.
With `--fail-on-regression`, the report lists the regressions that failed the run under **Checks that
failed**.

**What changed since the baseline** lists the [run facts](#run-facts) that differ, with both values. Without a
difference, the report leaves it out.

With more than one trial per case, a change must be larger than chance would explain (see
[Trials](#trials)). **Within noise** means that some pass counts changed and none by enough to count, and it
says so when the run still fails its checks. **Moved within noise** lists those changes, up to 25, with
both counts and the largest drops first. Read it as well as the verdict: a small number of trials misses
some real drops.

**Still failing** lists the cases whose verdict fails (see [When a case passes](#when-a-case-passes))
and did not just regress, each labelled with its failing scorers, "average below threshold" when every
scorer passed but the average fell short, or "task error". With trials it gives the number of trials that
failed. Under the scores, a line such as `contains: fails 4 cases that pass overall` names each scorer that
fails cases whose verdict passes.
A scorer that fails every case whose task ran is flagged in both reports as a possible scorer bug;
that warning does not change the exit code.

### Exit codes and thresholds

Exit codes are ready for CI:

- `0`: all checks passed.
- `1`: a threshold failed (`thresholds=` or `--fail-under exact_match=0.9`), a case regressed or a
  scorer's total fell by enough to count (see [Trials](#trials)) with `--fail-on-regression`, more than 5%
  of cases errored, or every task failed (see [When things go wrong](#when-things-go-wrong)).
- `2`: a usage or config error. These are found before any task of any eval runs:
  - a Python error or a `sys.exit()` while the eval file loads, such as a failed import; the last line on
    stderr names the file and the line;
  - a misspelled option of `Eval`, or in `runner_options` or `dataset_options`;
  - a trial count, `--limit` or `--sample` below 1;
  - a `--baseline` folder that is missing, or holds no saved run or an incomplete one, a damaged run that evalkit comes to while it
    [looks for the baseline](#run-folders-and-baselines), or an `--out` folder that can't be written to;
  - `run_facts` that are not strings, or a name in `match_facts` that they lack;
  - `--fail-on-regression` with a baseline that is [not comparable](#run-facts). `evalkit compare` prints or saves its
    report first;
  - a threshold outside 0 to 1, or on an unknown scorer or statistic, such as `"name:median"`.

After Ctrl-C a shell reads `130`, so CI never takes a run that you stopped for one that failed its checks.

evalkit loads the cases and the baseline of every selected eval first. If one eval writes a dataset that another
one reads, run them with two commands.

Thresholds apply to pass rates by default; `"name:mean"` (or `--fail-under name:mean=0.8`) applies
one to the mean, which suits continuous scores. `"name:pass@k"` and `"name:pass^k"` apply one to how
repeatable the cases are (see [Trials](#trials)). `case`, the verdict on the case as a whole, takes the
pass rate, `pass@k` and `pass^k`, and has no mean. Raise `FatalTaskError` from a task for errors that
retrying can't fix, such as a missing API key.

## When a case passes

Each scorer gives a case a value in [0, 1] and its own pass/fail, which drive the per-scorer pass
rates and regressions. The case as a whole passes when the **average of its scores meets the case
threshold** (default 0.5) and every **required** scorer passed. Set these in `runner_options`; here
`...` stands for the Eval's name, dataset and task:

```python
Eval(..., scorers=[ExactMatch(), Contains()],
     runner_options={"case_threshold": 0.75,            # raise the bar for the average
                     "required": ["exact_match"],       # this one must pass on its own
                     "weights": {"exact_match": 2}})    # optional: weight the average
```

So a scorer can fail on a case that passes. In `examples/recipes.py`, a wrong item in a well-formed answer
gets 0 from one scorer and 1 from the other. That averages 0.5, and the case **passes**. List a scorer in
`required` when its failure must fail the case. An LLM judge's overall score is left out of the average so its
dimensions aren't counted twice. Reports show the rule and the share of cases that passed, and
`thresholds={"case": 0.9}` can require a minimum.

In code, `result.failures()` returns the cases whose verdict failed (average below the case threshold,
a required scorer failed, or the task errored). `result.failures("exact_match")` returns the cases that
failed that one scorer, whatever their verdict.

## Trials

An LLM can pass a case once and fail it the next time. Set `Eval(trials=5)`, or pass `--trials 5` to
override it for one run, and every case runs 5 times. Each run of a case is a **trial** with its own
output and scores. Task calls, judge calls and cost all grow 5 times.

The summary and the report then show three numbers for the case verdict and for each scorer:

- **pass rate**: the share of all trials that passed.
- **pass@k**: the share of cases that passed at least one trial.
- **pass^k**: the share of cases that passed every trial.

`k` is always the number of trials per case. With 4 cases that pass 5, 3, 0 and 4 of their 5 trials, the
pass rate is 60%, pass@k is 75% and pass^k is 25%.

Use pass^k for something that must never happen, even once. Here `no_secrets` is a scorer you write, and one
failed trial of any case fails the run:

```python
Eval(..., scorers=[ExactMatch(), no_secrets], trials=5,
     thresholds={"exact_match": 0.8,             # 80% of all trials
                 "no_secrets:pass^k": 1.0})      # every trial of every case
```

Or on the command line, for an Eval that has this scorer:

```
evalkit run evals/support.py --trials 5 --fail-under 'no_secrets:pass^k=1.0'
```

With more than one trial, the error limit and every count of errors are over trials, so 1 errored trial
out of 20 is 5%. Retries happen inside one trial, and a `FatalTaskError` stops only its own trial.

### Comparing runs with trials

A case that passes some of its trials passes a different number each time, by chance. So a comparison
counts passes per case and scorer, and uses a **noise margin**:

- A scorer regresses on a case when it loses at least √N of its N trials, and improves when it gains that
  many: 3 of 5, or 4 of 10. With `--trials 5`, 5/5 to 2/5 is a regression and 5/5 to 3/5 is within noise.
- **The suite check** is the same test on each scorer's total over all cases that both runs have. It finds
  a change that hurts every case a little: four cases that each go from 5/5 to 3/5 take the total from 20/20
  to 12/20, and √20 is 4.5. The verdict then names the scorer and both totals, and `--fail-on-regression`
  fails the run. A scorer with a case that already regressed is not reported again.
- **A scorer that must always pass has no margin.** When its pass-rate or pass^k threshold is 1.0, as for
  `no_secrets` above, one lost trial is a regression. Each run saves its thresholds, and a comparison uses
  those of the newer run.
- **Errors are not worse answers.** A change that would not count if the errored trials had passed is
  labelled with the number of trials that errored ("5/5 to 2/5: 2 trials errored") and does not count. The
  error limit still applies to the run.

The automatic baseline has the same number of trials per case. If you pick one with another number, the
report warns and compares pass rates, with the margin of the smaller number of trials.

## When things go wrong

LLM calls fail now and then. A task that raises or times out, or a scorer that crashes, is recorded
on that case with its error, and the run carries on, so one timeout doesn't cost you a long run. A
crashing task zeroes every score for that case. A crashing scorer zeroes only its own score, and the
case verdict is the usual average with that score at 0. A judge whose samples partly fail keeps the
average of the samples that worked, and the case still counts as errored (see
[LLM-as-judge](#llm-as-judge-continuous-multi-dimensional-scores)). Retries with backoff
(`runner_options={"retries": 2}`) absorb most transient failures; raise `FatalTaskError` for ones
that retrying can't fix.

An answer that can't be written as JSON, such as a dict with a tuple as a key, does not cost you the trial either.
evalkit saves it as text, keeps the scores that it got, and prints how many trials this concerns. Such a trial has
`saved_as_text` in `results.jsonl`, with the places: `output`, `input`, `expected`, `metadata` or `scores.NAME`.

In a large dataset, a few errors hardly move the scores. Many of them usually share one cause, such as an
expired key or a bug in the task, and then the scores describe that cause and not your system. So:

- `evalkit run` fails when more than 5% of cases error (`Eval(max_error_rate=...)` or
  `--max-error-rate 10%` to change it) and prints the most common errors. A run in which every task
  failed fails at any limit, including `--max-error-rate 1`. With one trial per case and fewer than
  20 cases, one error is already above the default limit.
- Reports show the error count in the header and, when the run is above the limit, a **Don't trust these
  scores yet** warning near the top. They group errors by where they happened and what they say.
  `evalkit report` and `evalkit compare` use the limit saved with the run; `compare` uses the candidate's.
- Comparisons say how many regressions are errors rather than worse answers. With several trials per
  case, a change that only errors explain is not a regression (see [Trials](#trials)).
- A run above its limit is never used as the baseline for the next comparison.

## Running subsets with tags

A full run can be slow or cost money. Tag the cases, and you can run a few of them while you work and all of them
before a release.

```jsonl
{"id": "refund-loop", "input": "...", "expected": "...", "tags": ["quick", "money"]}
{"id": "emoji-name",  "input": "...", "expected": "...", "tags": ["names"]}
```

Tags can be a list or, in CSV, a comma- or space-separated string. Select them on the command line,
or name the selections on the Eval so every context runs the same thing:

```
evalkit run evals/support.py --tag quick                 # only the quick cases
evalkit run evals/support.py --tag money -x slow         # one topic, without its slow cases
evalkit run evals/support.py                             # every case
evalkit run evals/support.py --subset first-look         # a named subset (below)
```

Named subsets go on the Eval (`...` again stands for the rest of the Eval):

```python
Eval(..., subsets={"first-look": ["quick"],
                   "text": {"tags": ["names", "dates"], "exclude_tags": ["slow"]}})
```

`--tag` repeated means any of the tags (`--all-tags` for all of them), and `-x/--exclude-tag` drops cases.
Each run records its selection, and the automatic baseline has the same selection, so a run of the quick cases
is compared with an earlier run of the quick cases (see
[Run folders and baselines](#run-folders-and-baselines)). Reports add a **By tag** table of pass
rates per tag, with changes against the baseline. `evalkit list` shows each eval's tag counts and subsets. In
code: `ds.tagged("quick")`, `ds.untagged("slow")`, `ds.tag_counts`, `result.by_tag()`.

## LLM-as-judge: continuous, multi-dimensional scores

Exact match only works when there is one right string. For open-ended outputs, `LLMJudge` grades each
response on several rubric dimensions in one model call. The dataset (`tickets.jsonl`) and the task
(`reply_to_ticket`) are yours:

```python
from evalkit import CORRECTNESS, COMPLETENESS, SAFETY, Dimension, Eval, LLMJudge

tone = Dimension(
    "tone", "Is the reply polite and professional?",
    anchors={1: "Rude or dismissive.", 3: "Neutral but curt.", 5: "Warm and professional."},
    threshold=0.75,                       # normalized; 0.75 is a 4 on the 1-5 scale
)
judge = LLMJudge([CORRECTNESS, COMPLETENESS, SAFETY, tone],
                 instructions="Replies to customer support tickets.")

support = Eval(name="support-replies", dataset="tickets.jsonl", task=reply_to_ticket,
               scorers=[judge], thresholds={"safety": 1.0, "correctness:mean": 0.8})
```

Each dimension becomes its own score (`correctness`, `completeness`, `safety`, `tone`), plus a
weighted `judge` overall that passes only when every dimension passes. Each one gets a mean and pass
rate in the summary, its own thresholds, and its own regressions in the comparison report, and every
grade carries the judge's reasoning as its reason.

How it keeps grades consistent and checkable:

- **Anchored integer scales** (1-5 by default, `scale=` to change) with a written meaning per point.
  `CORRECTNESS`, `COMPLETENESS`, `RELEVANCE` and `SAFETY` are ready-made; `SAFETY` requires a 5 to pass.
- **Reasoning before the score** for every dimension, kept as the Score's reason.
- **Structured output**: the default client asks Claude for a JSON-schema response, and any answer is
  validated strictly. A malformed answer becomes a scorer error on that case, never a crash.
- **The graded output is treated as data**: the prompt tells the judge to ignore instructions inside it.
  When the input, the reference answer or the output holds a closing tag of the prompt's own sections, such as
  `</response>`, the prompt's tags change, so the text can't end its section, and the judge reads it unchanged.
- **`samples=3`** grades each case three times and averages, recording the spread in the score's
  metadata so unstable grades are visible. A sample that still fails after the client's own retries
  (the Anthropic SDK retries twice by default) counts the case as errored for the error limit. The
  judge's scores keep the average of the samples that worked, the case verdict uses those values, and
  each score's error reads, for example, `1 of 3 judge samples failed: ConnectionError: ...`. When
  every sample fails, the scores are errors with value 0.

The default client is `anthropic_judge()`: Claude Opus 5.5 (`claude-opus-5-5`) at medium effort,
with server-side refusal fallbacks on so a safety classifier declining a borderline case doesn't fail
the score. Change it with `LLMJudge(..., client=anthropic_judge(model=..., effort=...))`. Credentials
come from `ant auth login` or `ANTHROPIC_API_KEY`; install the `anthropic` extra
(see [Install](#install)).
Any function `(system, prompt, schema) -> str` (sync or async) works as a client, which is also how
the tests stub the judge.

`examples/qa_judge.py` grades open-ended answers this way; `QA_OFFLINE=1` runs it with stubs.

## The parts

**Dataset** (`evalkit/dataset.py`). Holds the cases and selects from them. It is an immutable,
ordered set of `Example(id, input, expected, metadata, tags)` with unique ids. Select with
`tagged(*tags)`, `untagged(*tags)`, `where(**metadata)`, `filter`, summarize with `stats()`, and
take parts with `sample(n, seed=0)`, `split(fraction, seed=0)` and `[a:b]`. A SHA-256 `fingerprint`
ties every run to the exact data it scored.

**Loaders** (`evalkit/loaders.py`). File formats live here, not in Dataset. `load_dataset(path)` picks
`.json`, `.jsonl` or `.csv` by extension, maps your field names (`input_field=`, `expected_field=`,
`id_field=`, `tags_field=`), folds extra columns into metadata, and fails on bad rows with the file and
record or line number. `dataset_from_records` builds one from dicts, `save_jsonl` writes one out, and
`register_loader(".parquet", fn)` adds a format without touching Dataset.

**Scorer** (`evalkit/scorers.py`). A protocol: a `name` and `score(example, output) -> Score`, sync or
async. `Score` holds a value in [0, 1], a pass/fail verdict, a human-readable reason, and an error
field that separates "the scorer crashed" from "the output was wrong". Write one as a class or with
`@scorer` on a function returning a bool, number, `(value, reason)` or `Score`. Built-ins:
`ExactMatch`, `RegexMatch` (full-match), `OneOf` and `Contains`, each taking an `extract=` step such as
`json_field("item")`, `JSONMatch` (strict format, on the raw output), and `LLMJudge` (above).
`AllOf([...])` passes when every child passes and `AnyOf([...])` when any does. A scorer that grades several
dimensions declares them in `names` and returns one `Score` per name; the runner treats each name as a scorer
of its own.

**Runner** (`evalkit/runner.py`). Applies a task (sync or async) to every example and every scorer to
every output. Bounded concurrency, per-task timeout, retries with exponential backoff, results in
dataset order, an `on_result` callback for progress or streaming. A failing task or scorer is recorded
on that example and the run carries on; task failures count as zero in the summary. Each case gets a
verdict (see [When a case passes](#when-a-case-passes)).

## Notes

- Sync tasks and sync scorers run in worker threads, so a blocking SDK client in them doesn't stall the run.
  Cheap checks set `blocking = False` (all built-ins do) and run inline.
- The client you give `LLMJudge` is not moved to a thread. A sync one blocks the whole run while it waits, so
  make it async.
- A sync task that hits `timeout_s` is marked failed, but its thread runs to completion in the
  background, since Python can't kill threads. Use an async task for hard cancellation.
- Inside Jupyter or any running event loop, call `await runner.arun(ds)`.

## Exercises

`exercises/` has three hands-on exercises, with starter files, checks and worked solutions.
Start with [exercises/README.md](../exercises/README.md).

## Develop

In a clone (see [Install](#install)):

```
pytest
RECIPES_OFFLINE=1 evalkit run examples/recipes.py       # the recipes example eval, no API key needed
QA_OFFLINE=1 evalkit run examples/qa_judge.py           # LLM-judged QA, with a stub judge
```

The test that compares the rules in `docs/how-it-works.html` with evalkit's needs Node, and is skipped without it.
