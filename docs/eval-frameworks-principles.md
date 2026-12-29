# Principles for eval frameworks

> In an entry marked "Decided", only what its status line says is decided is a rule for this project. The rest is a suggestion from research, and binds nobody.

These are design questions about evalkit itself. An entry can advise or decide something that evalkit does not do yet. For what it does today, see [SPEC.md](../SPEC.md).

Terms: a **grader** (or scorer) decides how good an output is. A **judge** is a grader that is itself a language model. A **trace** is the record of one run of one case: the input, the steps and the output. A **trial** is one run of one case, and a case can have several. A **dimension** is one quality that a judge grades, such as correctness. A **label** is a person's own verdict on an output, such as pass or fail.

### How do people read saved outputs and label them?

- **Usual practice:** Read real outputs, not only scores. (Established practice) Do it before writing graders: give each output a pass or fail and a short note on the first thing that went wrong, then group the notes into kinds of failure. Common starting numbers are 100 traces, with the first 30 or more read by a person. (Judgment)
- **When it does not fit:** Before there is any real output, start from known failures and support requests. When many people label at once, an existing labeling product can fit better than a small tool of your own.
- **Label:** Established practice for reading outputs, from two independent sources. Judgment for doing it before the graders and for every number: the two guides that say so use the same method and nearly the same numbers, so they count as one. The numbers are suggestions.
- **Sources:**
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for reading outputs: "You won't know if your graders are working well unless you read the transcripts and grades from many trials."
  - [Why is error analysis so important](https://hamel.dev/blog/posts/evals-faq/why-is-error-analysis-so-important-in-llm-evals-and-how-is-it-performed.html), for reading outputs: "Error analysis is the most important activity in evals."
  - [Why is error analysis so important](https://hamel.dev/blog/posts/evals-faq/why-is-error-analysis-so-important-in-llm-evals-and-how-is-it-performed.html), for the order: "Error analysis helps you decide what evals to write in the first place."
  - [Error analysis, Langfuse](https://langfuse.com/academy/monitoring/error-analysis.md), for the note: "Read each trace and write a free-text note about the first thing that went wrong."
  - [Error analysis walkthrough, Langfuse](https://langfuse.com/guides/cookbook/error-analysis-llm-applications.md), for the pass or fail: "Set `pass_fail_assessment` to Pass or Fail"
  - [How many examples do I need for an eval?](https://hamel.dev/blog/posts/evals-faq/how-many-examples-do-i-need-for-an-eval.html), for the numbers: "Start with 100 diverse traces and annotate at least the first 30 yourself."
  - [Error analysis walkthrough, Langfuse](https://langfuse.com/guides/cookbook/error-analysis-llm-applications.md), for the numbers: "You review the first 30-50 traces yourself, always"
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29, on one point only: evalkit gets a command that turns a saved run into a labels file, which a person fills in. It is not built yet, and its name, format and details are open. The rest of this entry stays a suggestion, its numbers included.

### Does a judge answer pass or fail, or give a grade from 1 to 5?

- **Usual practice:** Two guides advise pass or fail for each narrow question, and several narrow questions in place of one broad grade. (Judgment)
- **When it does not fit:** Use a scale when the size of the difference matters, and describe each step of the scale in words.
- **Label:** Judgment, because good sources disagree. Two guides prefer pass or fail. A 2026 study found that 0 to 5 agreed best with people, but it compared only 0-5, 0-10 and 0-100 and did not test pass or fail. It also cites earlier work in favor of finer scales.
- **Sources:**
  - [Evaluation best practices, OpenAI](https://developers.openai.com/api/docs/guides/evaluation-best-practices), for pass or fail: "Use pairwise comparison or pass/fail for more reliability"
  - [Why do you recommend binary evaluations](https://hamel.dev/blog/posts/evals-faq/why-do-you-recommend-binary-passfail-evaluations-instead-of-1-5-ratings-likert-scales.html), for pass or fail: "Binary evaluations force clearer thinking and more consistent labeling."
  - [Grading Scale Impact on LLM-as-a-Judge](https://arxiv.org/html/2601.03444v1), for a scale: "Aggregated over tasks, the grading scale of 0-5 yields the strongest human-LLM alignment."
  - [Grading Scale Impact on LLM-as-a-Judge](https://arxiv.org/html/2601.03444v1), for what it compared: "We use three grading scales: 0-5, 0-10, and 0-100."
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29: evalkit's judge answers pass or fail by default, and scales stay available as an option. This is not built yet: today the judge grades from 1 to 5 by default. The rest of this entry stays a suggestion.

### Does one judge call grade every dimension, or does each dimension get its own call?

- **Usual practice:** Give each dimension its own call when accuracy matters most, and share one call when cost matters most. Compare both on the same labeled examples before choosing. (Judgment)
- **When it does not fit:** One shared call is reasonable for long inputs, since the input is then paid for once.
- **Label:** Judgment. One publisher advises separate calls. One vendor of eval tools says that a shared call can agree less with people, and that it can save tokens.
- **Sources:**
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for separate calls: "grade each dimension with an isolated LLM-as-judge rather than using one to grade all dimensions."
  - [Multiple criteria, Arize Phoenix](https://arize.com/docs/phoenix/evaluation/how-to-evals/multiple-criteria.md), for the risk of a shared call: "combining many criteria in one generation can reduce agreement with human labels"
  - [Multiple criteria, Arize Phoenix](https://arize.com/docs/phoenix/evaluation/how-to-evals/multiple-criteria.md), for the cost: "Sharing the transcript across those checks can save input tokens, especially when the context is long."
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29: one shared call stays the default for now, and separate calls become an option. Look at the default again once both can be compared on labeled examples. The option is not built yet. The rest of this entry stays a suggestion.

### Which numbers show that a judge can be trusted, and on how many labels?

- **Usual practice:** Report the two kinds of mistake apart: how often the judge passes what a person failed, and how often it fails what a person passed. Keep some labels back, and use them once, after the judge prompt is finished. (Established practice) Set the minimum per class, so many passes and so many fails, and not only in total. Published advice is 30 to 50 of each in the labels used for tuning, and as many again in the labels kept back. An evaluation skill by the same author asks for 30 to 50 of each in the two sets together. (Judgment)
- **When it does not fit:** With few labels, show the count and each disagreement, and claim nothing about trust.
- **Label:** Established practice for the two kinds of mistake and for labels kept back, from independent sources. Judgment for the minimum per class, which rests on one author and on this calculation of our own: with no mistakes seen, the 95% Wilson interval (a range that likely holds the true rate) for the mistake rate still reaches about 13% on 25 labels of a class, and about 66% on 2. Judgment for Cohen's kappa (agreement corrected for chance), because the sources disagree on it. The numbers are suggestions, except those in the status line.
- **Sources:**
  - [Agreement Metrics for LLM-as-Judge Evaluation](https://arxiv.org/html/2606.00093v1), for the two kinds of mistake, about accuracy, F1, kappa and similar single numbers: "so none distinguishes a judge that misses positives from one that over-predicts them."
  - [validate-evaluator, by hamelsmu, on a third-party registry](https://tessl.io/registry/skills/github/hamelsmu/evals-skills/validate-evaluator), for the two kinds of mistake (TPR is how often the judge passes what a person passed, TNR how often it fails what a person failed): "Use TPR/TNR, not Precision/Recall or raw accuracy."
  - [How many examples do I need for an eval?](https://hamel.dev/blog/posts/evals-faq/how-many-examples-do-i-need-for-an-eval.html), for labels kept back: "Reserve the remaining 40 to 45 percent for one final test."
  - [How to calibrate an LLM judge, ZenML](https://www.zenml.io/evals/llm-judge-calibration.md), for labels kept back: "Run the frozen version on Test."
  - [How many examples do I need for an eval?](https://hamel.dev/blog/posts/evals-faq/how-many-examples-do-i-need-for-an-eval.html), for the minimum per class: "When possible, include 30 to 50 Pass examples and 30 to 50 Fail examples in both the dev and test sets."
  - [validate-evaluator, by hamelsmu, on a third-party registry](https://tessl.io/registry/skills/github/hamelsmu/evals-skills/validate-evaluator), for the lower minimum: "Target: 30-50 examples of each class (Pass and Fail) across dev and test combined."
  - [Agreement Metrics for LLM-as-Judge Evaluation](https://arxiv.org/html/2606.00093v1), in favor of kappa: "the one agreement coefficient that adds information"
  - [Balanced Accuracy](https://arxiv.org/html/2512.08121v1), against kappa when one class is rare: "their chance-correction terms can cause the metric to collapse toward zero"
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29: at least 30 passes and 30 fails per dimension, counted separately for the tuning labels and the labels kept back. This is the default of a setting, and it replaces the minimum of 50 labels in total that SPEC.md still plans. Only the labels kept back can support a claim that the judge was tested. This is not built yet. The use of kappa is not decided. The rest of this entry stays a suggestion.

### Can a saved run be graded again without running the task again?

- **Usual practice:** Yes. Tools keep the outputs and let a new or changed grader run on them. (Established practice) Save the new grades as a new result that names its source run, and keep the old one. (Judgment)
- **When it does not fit:** When the grader needs something the run did not save, such as a file that is gone, the task has to run again.
- **Label:** Established practice for grading again, from the documentation of three independent tools. Judgment for saving a new result, from our own reasoning: tools also offer overwriting.
- **Sources:**
  - [inspect score, Inspect](https://inspect.aisi.org.uk/reference/inspect_score.html), for grading again: "Score a previous evaluation run."
  - [Interpret evaluation results, Braintrust](https://docs.braintrust.dev/evaluate/interpret-results.md), for grading again: "You can add scores and classifications to an experiment after it runs, without re-running its task."
  - [Rescore persisted runs, Mistral](https://docs.mistral.ai/studio/observability/evaluations/advanced-guides/rescoring), for grading again: "An expensive task execution should be produced once and scored as many times as you like."
  - [inspect score, Inspect](https://inspect.aisi.org.uk/reference/inspect_score.html), for the choice to overwrite: "Whether to append or overwrite the existing scores."
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29: evalkit can grade a saved run again without running the task. That saves a new result that names its source run, and leaves the source run untouched. It is not built yet, and will be built together with judge calibration. The rest of this entry stays a suggestion.

### Does the tool write a first eval for a new user?

- **Usual practice:** Several tools have a command that writes a small working example to edit. (Established practice) Make it run at once, with no key and no network, and have it print the next command. (Judgment)
- **When it does not fit:** A library that people only import, and never start from a terminal, can use a page to copy from.
- **Label:** Established practice that such commands are common, from the documentation of two independent tools. Judgment for running with no key and no network, from our own reasoning.
- **Sources:**
  - [Getting started, promptfoo](https://promptfoo.dev/docs/getting-started/), for the command: "Set up your first config file with a pre-built example"
  - [init, Vally](https://microsoft.github.io/vally/reference/cli/init/), for the command: "scaffolds a starter `eval.yaml` so you don’t have to write your first spec from scratch."
  - [init, Vally](https://microsoft.github.io/vally/reference/cli/init/), for the next command: "Prints the next commands to run after scaffolding."
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29: evalkit gets an `init` command that writes one short eval file and a few made-up cases, runs with no key and no network, refuses to overwrite existing files, and prints the next command. It is not built yet. The rest of this entry stays a suggestion.

### How does a user find out that a grader is wrong before trusting its scores?

- **Usual practice:** Give the graders a known good answer for each case, and check that it passes. (Established practice) Also give them an empty or a wrong answer, and check that it fails. (Judgment)
- **When it does not fit:** An open question with no single good answer needs labeled examples in place of one reference answer.
- **Label:** Established practice for the known good answer, from two independent sources. Judgment for the bad answer, which rests on one benchmark.
- **Sources:**
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for the good answer: "This proves that the task is solvable and verifies graders are correctly configured."
  - [Terminal-Bench 2.0](https://arxiv.org/html/2601.11868v1), for the good answer: "an automated workflow ran the task's oracle solution to ensure solvability."
  - [Terminal-Bench 2.0](https://arxiv.org/html/2601.11868v1), for the bad answer: "a no-op “dummy” agent should fail the task"
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29: evalkit gets a command that tests the graders of an eval without calling the task. It checks that a known good answer passes and that an empty or wrong answer fails. When the eval uses a judge, it says how many judge calls it will make before it starts. It is not built yet, and its name is open. The rest of this entry stays a suggestion.

### Are there ready-made checks for an agent's tool calls?

- **Usual practice:** Tools compare the calls an agent made with the expected ones, in several degrees of strictness: the same calls in the same order, or the needed calls in any order. (Established practice) Grade the result first, and check calls only where a call is itself a requirement. Prefer the loose forms. (Judgment)
- **When it does not fit:** Use the strict form when the order is a rule, such as asking for approval before a payment.
- **Label:** Established practice for the kinds of comparison, from the documentation of two independent tools. Judgment for result first and for the loose forms: one publisher warns against strict checks, while one tool makes the strict form its default.
- **Sources:**
  - [Evaluation criteria, Agent Development Kit](https://adk.dev/evaluate/criteria/index.md), for any order: "Use `ANY_ORDER` match when you want to ensure certain key tool calls occur, but do not care about their order"
  - [Trajectory evals, LangSmith](https://docs.langchain.com/langsmith/trajectory-evals.md), for any order: "allows the same tool calls in any order"
  - [Trajectory evals, LangSmith](https://docs.langchain.com/langsmith/trajectory-evals.md), for the same order: "ensures trajectories contain identical messages in the same order with the same tool calls"
  - [Evaluation criteria, Agent Development Kit](https://adk.dev/evaluate/criteria/index.md), for the same order, and for the strict default: "By default, `tool_trajectory_avg_score` uses `EXACT` match type."
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for result first: "it’s often better to grade what the agent produced, not the path it took."
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), against strict checks: "We've found this approach too rigid and results in overly brittle tests"
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29: evalkit gets three checks: a tool was used, a tool was not used, and tools were called in a given order with other calls allowed in between. There is no check that every step matches exactly. The three are not built yet. The rest of this entry stays a suggestion.

### Does a report say how uncertain a pass rate is?

- **Usual practice:** Show the uncertainty beside the score. (Established practice) For pass or fail results on a small set, use a method made for small counts, such as the Wilson interval, a range that likely holds the true rate. Count cases and not trials as the sample, since trials of one case resemble each other. (Judgment)
- **When it does not fit:** While fixing graders on a few cases, when nobody draws a conclusion from the rate.
- **Label:** Established practice for showing uncertainty, from two independent papers. Judgment for the Wilson interval, which rests on one paper, and for counting cases, which is our own reasoning from the advice on related questions.
- **Sources:**
  - [Adding Error Bars to Evals](https://arxiv.org/html/2411.00640v1), for showing uncertainty: "We suggest reporting the standard error of the mean alongside (beneath) the mean when reporting eval scores."
  - [Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints](https://arxiv.org/html/2503.01747), for showing uncertainty and for the Wilson interval (WS): "We would, therefore, recommend using WS or Bayesian intervals in practice."
  - [Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints](https://arxiv.org/html/2503.01747), for why the common method, based on the central limit theorem (CLT), fails on small sets: "CLT-based methods perform very poorly, usually dramatically underestimating uncertainty"
  - [Adding Error Bars to Evals](https://arxiv.org/html/2411.00640v1), for related questions: "When questions are drawn in related groups, computing clustered standard errors"
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29: the report on a single run shows a 95% Wilson range beside each pass rate, and says that the range covers only chance from having few cases. It changes no threshold, exit code or comparison. This is not built yet. The rest of this entry stays a suggestion.

### When should someone use another eval tool instead of a small local framework?

- **Usual practice:** Pick by the one thing the small framework lacks, and pick quickly, since the cases and graders matter more than the tool. (Judgment) Tools that document such a strength (Established practice for what each one does):
  - Agents that run code or shell commands in isolation: Inspect or Harbor.
  - Security testing with attacks (red teaming), or one prompt tried on many models: promptfoo.
  - Conversations with a simulated user: DeepEval.
  - Scoring live production traffic, or a team that reviews and labels in a shared web page: LangSmith or Langfuse.
- **When it does not fit:** Stay with the small framework when the work is offline, one person or a small team owns it, the graders are mostly your own code, and the question is what a change made better or worse. For a few checks with one right answer and no repeated trials, a plain test suite is enough.
- **Label:** Established practice for what each tool does, from its own documentation. Judgment for which one to pick and for picking quickly: that is our reasoning, helped by two authors who put less weight on comparing features. No source without something to sell was found that compares these tools head to head.
- **Sources:**
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for picking quickly: "quickly pick a framework that fits your workflow, then invest your energy in the evals themselves"
  - [AI Evals FAQ](https://hamel.dev/blog/posts/evals-faq/), for picking quickly, about vendors: "It would be futile to compare their features."
  - [Inspect](https://inspect.aisi.org.uk/), for isolation: "A sandboxing system that supports running untrusted model code in Docker, Kubernetes, Modal, Proxmox, Vagrant"
  - [Harbor documentation](https://docs.harborframework.com/), for isolation: "Harbor is a framework for running any agent with any model on any task in any sandbox in parallel."
  - [promptfoo README](https://raw.githubusercontent.com/promptfoo/promptfoo/main/README.md), for security testing: "Secure your LLM apps with red teaming and vulnerability scanning"
  - [promptfoo README](https://raw.githubusercontent.com/promptfoo/promptfoo/main/README.md), for many models: "Compare models side-by-side (OpenAI, Anthropic, Azure, Bedrock, Ollama, and more)"
  - [promptfoo README](https://raw.githubusercontent.com/promptfoo/promptfoo/main/README.md), for who owns it: "Promptfoo is now part of OpenAI."
  - [Conversation simulator, DeepEval](https://www.deepeval.com/docs/conversation-simulator), for simulated users: "The simulator model role-plays the user and generates each next user message."
  - [Evaluation concepts, LangSmith](https://docs.langchain.com/langsmith/evaluation-concepts.md), for live traffic: "Online evaluations run on runs and threads from production traffic."
  - [Evaluation overview, Langfuse](https://langfuse.com/docs/evaluation/overview), for live traffic: "This covers both evaluating production traffic and evaluating experiments"
  - [Annotation queues, LangSmith](https://docs.langchain.com/langsmith/annotation-queues), for team review: "Annotation queues give human reviewers a focused workflow for attaching feedback to specific runs or threads."
  - [Annotation queues, Langfuse](https://langfuse.com/docs/evaluation/evaluation-methods/annotation-queues.md), for team review: "built for domain experts to add scores and comments to traces, observations or sessions."
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29: evalkit's docs get a short section on when to use another tool, in why-evalkit.md and linked from the README. There are no plans to build the four strengths in the list above into evalkit. The section is not written yet. The rest of this entry stays a suggestion.

### Are the recorded facts about a run checked again when it ends?

- **Usual practice:** Build tools check whether an input file changed while the work was running, and do not trust the result as if nothing had changed. (Established practice, for build tools) For an eval, read the facts again at the end. When one differs, keep the results, say which fact changed, and do not compare that run with others. (Judgment)
- **When it does not fit:** Facts that cannot change during a run, such as a fixed model name. A fact that is different on every read, such as the current time, would always raise the alarm, so it should not be a fact. A check at both ends also misses a file that was changed and then changed back.
- **Label:** Established practice for build tools, from the documentation and the source code notes of two independent tools. Judgment for evals: that is our own reasoning from the build tools. No eval tool was found that documents such a check, after a short search. A changed file does not prove that the run used the new version, because a program may have loaded the file at the start. The careful choice is to treat the run as uncertain, as one of the build tools does.
- **Sources:**
  - [Command-line reference, Bazel](https://bazel.build/reference/command-line-reference), for the check, about its flag `guard_against_concurrent_changes`: "The default is 'lite', which only checks source files in the main repository."
  - [Command-line reference, Bazel](https://bazel.build/reference/command-line-reference), for the risk of turning the check off: "This is not recommended, as the cache may be polluted"
  - [Fingerprint module, Cargo source code](https://doc.rust-lang.org/nightly/nightly-rustc/src/cargo/compiler/fingerprint/mod.rs.html), for the check: "This captures when the build starts, to track when units were built and detect files changed during the build."
  - [Fingerprint module, Cargo source code](https://doc.rust-lang.org/nightly/nightly-rustc/src/cargo/compiler/fingerprint/mod.rs.html), for the careful choice: "Cargo can't know whether or not the file was included in the build, so it takes a conservative approach"
- **Checked:** 2026-12-29
- **Status:** Decided, 2026-12-29: evalkit reads the facts again after the last trial. When one differs, it keeps and shows the results, and names the fact with both values. When the changed fact is one that must match between runs (`match_facts`), the run is never an automatic baseline, and a comparison with it says "Not comparable". A change in any other fact is only shown. This is not built yet: today evalkit reads the facts once, before the first trial. The rest of this entry stays a suggestion.
