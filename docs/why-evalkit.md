# evalkit: why it exists and how it works

Read this first if you have never built an evaluation for an AI system. It explains the ideas behind evalkit
and the reasons for its main design choices. The [guide](guide.md) shows the code, and the spec
([SPEC.md](../SPEC.md)) holds the exact behavior. The terms in bold are in the glossary at the end.

## What an eval is

An **evaluation**, or **eval**, is a repeatable test of an AI system. You give the system a fixed set of
inputs, grade what comes back, and save the grades so you can compare one version of the system with the
next.

An eval in evalkit has these parts:

| Part | What it is |
|---|---|
| **Dataset** | A fixed list of **cases**. Each case has an id, an input, and usually an expected answer. |
| **Task** | The system you want to test: a Python function from an input to an output, which can call a model. |
| **Scorer** | Code that grades one output. An eval can have several. |
| **Runner** | Gives every case to the task and every output to every scorer, and collects the results. |

An ordinary test has one right result, and it passes or fails. The output of a model often has no single right
form, so evalkit grades differently in two ways.

**A score is a number from 0 to 1.** An answer that names two of three items can get part of the points. Each scorer
also says whether the score is good enough to pass.

**One output can get several scores.** An answer can have every fact right and still leave out half of what was
asked. Reports show each score on its own line, so a change that helps one and hurts another shows up as both.

### When does a case pass?

A case passes when the average of its scores meets the **case threshold** (0.5 by default) and every scorer
marked as **required** passed. So a scorer can fail on a case that passes.

The example below has two scorers. One checks that the answer names the right item, and one checks that the
answer is well-formed. An answer in good form with the wrong item gets 0 and 1. The average is 0.5, so the case
passes. If a wrong item must fail the case, mark that scorer as required.

## The problem evalkit solves

You edit a prompt, swap a model or change a tool. Did the results get better or worse? The usual check is a spot
check: try a few inputs and judge the outputs by eye. That covers a handful of inputs, depends on who looks, and
leaves no record to compare against next time.

evalkit keeps the cases, the grading and the results fixed and saved, so the question has an answer you can
check. It is small on purpose: you should be able to read each module in one sitting, and add a scorer or a
file format without changing the core.

## What evalkit does

evalkit:

- loads cases from JSON, JSONL or CSV files;
- runs the task on every case, many at once, and catches errors case by case so one failure does not stop
  the run;
- grades each output with scorers: exact match, regular expressions, JSON checks, your own Python functions, or an
  LLM judge (a model that grades against a written rubric);
- saves each run in its own folder, compares it with a baseline run, and writes a Markdown report;
- exits with code 0, 1 or 2 so CI can act on the result.

**Tags** let you run part of a dataset. For example, tag some cases `quick`, run only those with `--tag quick`
while you work, and run all of them before a release. A named **subset** saves such a selection in the eval file.

## A worked example: did the new prompt help?

`examples/recipes.py` turns one line of a recipe into its item, amount and unit. It runs without an API key: a
small parser stands in for the model, and `RECIPES_STUB=v2` switches to a second version of the parser, as if you
had changed the prompt.

```
RECIPES_OFFLINE=1 evalkit run examples/recipes.py
RECIPES_OFFLINE=1 RECIPES_STUB=v2 evalkit run examples/recipes.py
```

Each case is a line and the item it should give:

```
eggs,3 large eggs,eggs
olive-oil,"olive oil, to fry",olive oil
```

The first run gets 7 of 8 items right and becomes the **baseline**. The second is compared with it. evalkit
picks the baseline itself: the newest saved run of the same eval with the same case selection and trial count,
in which at least one task succeeded and the error rate stayed within its limit. If the eval names **run facts** that
must match, such as the judge's model, they have to be equal too. evalkit picks the baseline before the first task
runs, and matches cases by id.

A **regression** is a case that a scorer passed in the baseline and fails now. An **improvement** is the reverse.
The case as a whole can still pass.

The second run also gets 7 of 8 right, so the pass rate says that nothing changed. The report opens with this:

> **Mixed.** 1 case(s) improved and 1 regressed. Review the regressions before shipping.

The first version answers "large eggs" for the eggs. The second takes only the last word, which fixes the eggs and
turns the olive oil into "oil". The report lists both cases with both outputs. You can read it in
[example-comparison-report.md](../examples/example-comparison-report.md).

When there is a baseline, the report opens with one of these verdicts:

| Verdict | Meaning |
|---|---|
| Better | Some cases improved and none regressed. |
| Worse | Some cases regressed and none improved. |
| Mixed | Some cases improved and some regressed. |
| Within noise | With trials, some pass counts moved, none by enough to count. |
| No change | Every shared case kept the same verdict (with trials, the same pass count) on every scorer. |

With trials, a scorer's total over all cases can also count as a change (see "Trials and flaky cases"). The
verdict then names that scorer and both totals.

Two runs that were graded in different ways can't be compared: a stricter judge would look like a worse system. So
when a run fact that must match differs or is missing, the report opens with **Not comparable** in place of a verdict,
shows both values, and goes on with the new run alone. evalkit never picks such a run itself. It says how many it
passed over, and why.

The exit code tells CI what happened: 0 when every check passed, 1 when a quality check failed, 2 when the run was
set up wrong. With `--fail-on-regression`, any regression fails the build, and naming a baseline that is not comparable
is a setup error.

## Three design choices and the failures they prevent

### The error alarm

Errors are caught case by case. A task that crashes or times out scores 0 on every scorer; a scorer that
crashes scores 0 for that scorer only. Either way the error is recorded on the case and the run carries on, so
one timeout does not cost a long run.

Many errors usually share one cause, such as an expired key or a bug in the task, and then the scores describe
that cause and not your system. So when more than 5% of cases error (the default limit), evalkit:

- fails the run with exit code 1;
- warns "Don't trust these scores yet" near the top of the report;
- never uses that run as a baseline.

Without the alarm, a run with expired credentials would score near zero and read as a huge regression. Worse,
it could become the baseline that the next real run is compared against.

A judge sample that still fails after retries makes its case count as errored, and a run in which every task
failed always fails.

### Trials and flaky cases

The same input can get a different answer on a different run. A **trial** is one attempt at one case. With
trials set to N, evalkit runs each case N times and counts the passes. A case that passes some of its trials
and fails others is **flaky**, and its count moves from run to run by chance.

A comparison therefore uses a **noise margin**:

- A scorer regresses on a case only when it loses at least the square root of N of its N trials, which is
  3 of 5.
- The same rule on each scorer's total over all cases catches a change that hurts every case a little.
- Smaller moves are listed under "Moved within noise" with both counts.
- A scorer that must always pass, meaning its pass-rate or pass^k threshold is 1.0, gets no margin: one lost
  trial is a regression.
- With more than one trial, a change that counts only because trials errored is labelled "errored" and left to
  the error alarm.

The margin matters because chance alone moves counts. Take four cases at 5 trials and a scorer that truly
passes 95% of the time: if every slip from "all passed" to "some passed" counted, about half of all
comparisons would report a regression when nothing had changed. The cost is that 5 trials miss some real
drops, so read the list as well as the verdict.

Trials also produce two suite numbers:

- **pass@k** is the chance that at least one of k attempts passes.
- **pass^k** is the chance that all k attempts pass.

For a case with 5 trials and 3 passes: pass@1 and pass^1 are both 0.6; pass@2 is 0.9 and
pass^2 is 0.3 (picking 2 of the 5 trials).

### A judge you can check

An **LLM judge** is a scorer that asks a model to grade an output against a **rubric**: a list of dimensions,
each with a description and a written meaning for points on a 1 to 5 scale. It writes its reasoning before each
grade, and evalkit saves it with the grade in `results.jsonl`. A report on one run shows the start of it beside
the failing cases, up to 25 for each score.

A judge can be wrong in the same way every time, so read its reasons, and grade some outputs yourself before you
trust it.

## What evalkit leaves out

evalkit does not:

- generate evals or test cases;
- fetch cases from other systems;
- sample live traffic or judge it online.

The first item is a choice. Good evals are slow to build: choosing the cases and writing the rubrics is the work,
and it stays with you.

## When to use another tool

evalkit fits when the work is offline, one person or a small team owns it, most graders are your own code, and the
question is what a change made better or worse.

For some needs, another tool is the better choice. There are no plans to build the first four into evalkit:

| What you need | Where to look |
|---|---|
| Run agents that execute code or shell commands, in isolation | [Inspect](https://inspect.aisi.org.uk/sandboxing.html) has sandboxes for code that a model writes. [Harbor](https://docs.harborframework.com/) runs agents on tasks that each have a sandbox. |
| Attack your app to find security holes, or see many models side by side | [promptfoo](https://github.com/promptfoo/promptfoo) does both. |
| Hold a conversation with a simulated user | [DeepEval](https://deepeval.com/docs/conversation-simulator) has a model that plays the user and writes each next message. |
| Score live traffic, or review and label outputs as a team on a shared page | [LangSmith](https://docs.langchain.com/langsmith/evaluation-concepts) and [Langfuse](https://langfuse.com/docs/evaluation/overview) do both. |
| Make a few checks that have one right answer, with no repeated trials | A plain test suite, for example with [pytest](https://docs.pytest.org/). |
| Test a skill in a Claude Code plugin | [`claude plugin eval`](https://code.claude.com/docs/en/plugin-evals) runs the plugin on your cases, and again without the plugin. |

The table is no ranking. It follows each tool's own documentation as of 2026-12-29. The tools do more than it says,
and there are others.

evalkit calls your task as an ordinary Python function, with all your rights. If the task runs an agent that
executes code, isolating it is up to the task.

## Glossary

**Baseline.** The earlier run a new run is compared against. evalkit picks the newest saved run of the
same eval with the same case selection, trial count and named run facts, in which at least one task succeeded and
the error rate stayed within its limit.

**Candidate.** The run that is compared with the baseline, usually the newer of the two.

**Case.** One item in a dataset: an id, an input, usually an expected answer, optional tags, and other
fields kept as metadata.

**Case threshold.** The minimum average score a case needs to pass. Default 0.5.

**CI (continuous integration).** A system that runs checks automatically on each change. evalkit works
with any CI system through its exit codes.

**Dataset.** An ordered, unchangeable list of cases with unique ids.

**Dimension.** One quality a judge grades, such as correctness or safety. Each dimension becomes its own
score.

**Error alarm.** The rule that a run fails (exit 1) and never becomes a baseline when more than 5% of cases
error (by default; the limit is a setting, `max_error_rate` or `--max-error-rate`). With trials, the unit
is one trial of one case.

**Eval (evaluation).** A repeatable test of an AI system: fixed cases, scorers, and saved results.

**Exit code.** The number evalkit returns when it finishes. 0: every check passed. 1: a quality check
failed. 2: a setup or usage error.

**Fingerprint.** A hash of a dataset's cases. Every run records it, so a run is tied to the exact data it
scored.

**Flaky.** A case that passes some of its trials and fails others.

**Improvement.** A case that a scorer failed in the baseline and passes now (with trials, a case where a scorer
gains at least the noise margin, or gains any trial if it must always pass).

**Judge (LLM judge).** A scorer that asks a model to grade an output against a rubric. Judge samples
(grading the same output several times) are separate from trials (running the task several times).

**Noise margin.** How far a pass count must move before a comparison counts it: the square root of the number
of trials, so 3 of 5. A scorer that must always pass has no margin.

**pass@k.** The chance that at least one of k attempts at a case passes, averaged over cases.

**pass^k.** The chance that all k attempts at a case pass, averaged over cases. Stricter than pass@k.

**Regression.** A case that a scorer passed in the baseline and fails now (with trials, a case where a scorer
loses at least the noise margin, or loses any trial if it must always pass).

**Required.** A mark on a scorer: a case passes only when this scorer passed it, whatever the average score.

**Rubric.** The written grading guide a judge follows: dimensions, descriptions, and the meaning of points
on the scale.

**Run facts.** What shaped a run, as short texts that the eval gives: a prompt's version, the judge's model. A
comparison shows the ones that changed. The ones that the eval names in `match_facts` must be equal, or the two runs
are not comparable.

**Run folder.** The folder where evalkit saves one run: its settings and summary, its results, and the report.

**Runner.** The part of evalkit that gives every case to the task and every output to every scorer, and collects
the results.

**Scorer.** Code that grades one output and returns a value from 0 to 1 with a pass or fail.

**Subset.** A named selection of cases by tag, such as `first-look`, so the same selection runs the same
way in every context.

**Tag.** A label on a case, such as `quick`, `slow` or `dates`, used to select cases.

**Task.** The system under test: any Python function from an input to an output. It can call a model.

**Trial.** One attempt at one case. With N trials, each case runs N times.
