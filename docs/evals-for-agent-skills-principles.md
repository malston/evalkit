# Principles for evals of agent skills

> Only an entry marked "Decided" is a rule for this project. An entry marked "Open" is a suggestion from research, and binds nobody until it is decided.

These rules are for testing an agent skill with evalkit, which this file also calls the framework. They don't limit what evalkit can do: see [SPEC.md](../SPEC.md).

Terms: a **skill** is a folder with a `SKILL.md` file that an agent loads when a task matches its description. The **harness** is the program that runs the model as an agent. A **trial** is one run of one case. An **arm** is one side of a comparison, such as "with the skill". A skill **triggers** when the agent loads it.

### Use the agent's own skill eval command, or a general eval framework?

- **Usual practice:** For a skill shipped in a Claude Code plugin, `claude plugin eval` already runs each case with and without the plugin and grades it. (Established practice) Use a general framework for what it leaves out: graders written in code, and agents other than Claude Code. (Judgment)
- **When it does not fit:** The built-in command is enough when pattern, tool-call, file and model graders cover the checks and only one agent matters.
- **Label:** Established practice for what the command does, since it rests on the tool's own documentation. Judgment for when to use something else: that is our reading of the same page, which describes no command that compares two saved runs.
- **Sources:**
  - [Test plugins with evals](https://code.claude.com/docs/en/plugin-evals.md), for the two arms: "To separate the two, a case's runs are repeated without it, which produces two scores, `WITH` and `W/OUT`."
  - [Test plugins with evals](https://code.claude.com/docs/en/plugin-evals.md), for the missing code graders: "There are no custom-code graders."
- **Checked:** 2026-12-27
- **Status:** Decided, 2026-12-27: evalkit gets no part that runs a skill. The task does that, and evalkit grades the output and compares the runs. One worked example is to follow.

### What is a skill's result compared with?

- **Usual practice:** Run the same cases with the skill and without it, and report the difference. (Established practice) When changing an existing skill, compare with its previous version. (Judgment)
- **When it does not fit:** Skip the arm without the skill while fixing graders, or when only the change between two versions matters.
- **Label:** Established practice for with and without, from two independent sources. Judgment for the previous version, which rests on one guide. Judgment for leaving a "was the skill used" check out of this comparison: it rests on one tool's documentation and on the logic that the check can never pass without the skill.
- **Sources:**
  - [Evaluating skill output quality](https://agentskills.io/skill-creation/evaluating-skills.md), for with and without: "The core pattern is to run each test case twice: once **with the skill** and once **without it** (or with a previous version)."
  - [Evaluate Agent Skills Before Publication](https://docs.nvidia.com/skills/evaluating-agent-skills), for with and without: "an agent attempts a fixed set of tasks twice, once with the skill loaded and once without, and the difference is recorded."
  - [Evaluating skill output quality](https://agentskills.io/skill-creation/evaluating-skills.md), for the previous version: "When improving an existing skill, use the previous version as your baseline."
  - [Test plugins with evals](https://code.claude.com/docs/en/plugin-evals.md), for leaving the check out: "A check like "the skill was invoked" can never pass without the plugin, so counting it would push the without-arm toward zero and inflate `Δ`."
- **Checked:** 2026-12-27
- **Status:** Decided, 2026-12-27: the previous version is the everyday comparison; run without the skill only after a big change or with a new model.

### Which facts about a run must match before two runs are compared?

- **Usual practice:** Record the model and the harness version with every run, and keep both fixed while the skill changes. (Established practice) Treat the skill's own content as the thing that changed: record it, and do not require it to match. (Judgment)
- **When it does not fit:** When the question is about a new model or a new harness version, that one is allowed to differ and the skill stays fixed.
- **Label:** Established practice for the model and harness, from independent sources. Judgment for the skill's content, from our own reasoning.
- **Sources:**
  - [Compare Harnesses](https://docs.nvidia.com/nemo/gym/evaluation/harness), for the harness changing the score: "Two harnesses can produce materially different scores on the same model and tasks"
  - [Compare Harnesses](https://docs.nvidia.com/nemo/gym/evaluation/harness), for recording the version: "Copy the version from the startup log to repeat the run."
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for model and harness together: "When we evaluate “an agent,” we're evaluating the harness and the model working together."
  - [Test plugins with evals](https://code.claude.com/docs/en/plugin-evals.md), for fixing the model: "Pin it in CI so a model rollout isn't mistaken for a plugin regression"
- **Checked:** 2026-12-27
- **Status:** Decided, 2026-12-27: when a skill is tested, the model and the Claude Code version must both match. Evals of other things choose their own facts.

### Are "does it trigger" and "does it help" one eval or two?

- **Usual practice:** Measure them separately, and include prompts where the skill should stay unused. (Established practice) The best of those are near misses, which share words with the skill but need something else. Common starting numbers are 8 to 10 prompts of each kind, 3 runs each, and a pass when the skill triggers in more than half the runs. (Judgment)
- **When it does not fit:** A skill that only a person starts by name has no triggering to test.
- **Label:** Established practice for measuring separately and for the negative prompts. Judgment for near misses and for every number, which rest on one guide. The numbers are suggestions.
- **Sources:**
  - [Extend Claude with skills](https://code.claude.com/docs/en/skills.md), for measuring separately: "To know a skill is working, measure separately whether Claude invokes it on the prompts it should, and whether the output matches what you expect when it does."
  - [Evaluate Agent Skills Before Publication](https://docs.nvidia.com/skills/evaluating-agent-skills), for negative prompts: "Include negative cases, where the correct behavior is for the agent *not* to use the skill."
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for negative prompts: "Test both the cases where a behavior should occur and where it shouldn't."
  - [Optimizing skill descriptions](https://agentskills.io/skill-creation/optimizing-descriptions.md), for the prompt count: "Aim for about 20 queries: 8-10 that should trigger and 8-10 that shouldn't."
  - [Optimizing skill descriptions](https://agentskills.io/skill-creation/optimizing-descriptions.md), for the runs: "Run each query multiple times (3 is a reasonable starting point) and compute a **trigger rate**: the fraction of runs where the skill was invoked."
  - [Optimizing skill descriptions](https://agentskills.io/skill-creation/optimizing-descriptions.md), for the limit: "A should-trigger query passes if its trigger rate is above a threshold (0.5 is a reasonable default)."
- **Checked:** 2026-12-27
- **Status:** Decided, 2026-12-27: no triggering tests for now; add them if a skill is not used when it should be.

### How is each trial kept clean?

- **Usual practice:** Start every trial in a fresh, isolated environment, with no files, settings or conversation left from another one. (Established practice) A new temporary folder with separate agent settings is the light form. A container is the strong form. (Judgment)
- **When it does not fit:** A prompt that only asks for text needs a fresh session but no container. Use a container or a sandbox when the agent may run shell commands.
- **Label:** Established practice for the clean start, from two independent sources. Judgment for folder or container. Established practice for how Claude Code behaves in the warnings below, from the tool's own documentation. Judgment for what follows from it for a test.
- **Warnings for Claude Code:**
  - Without `--bare`, `claude -p` loads what is set up in `~/.claude`. A skill or plugin installed there is then present in the arm that should run without it.
  - `--bare` keeps those out, but it also hides the list of skills from the model, so it does not suit a triggering test. It is due to become the default for `claude -p`.
  - `--bare` does not run a plugin's hooks, so it does not suit a plugin that depends on them.
  - A failed run can look like an answer, so check `is_error` first.
- **Sources:**
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for the clean start: "Each trial should be “isolated” by starting from a clean environment."
  - [SkillsBench, version 1](https://arxiv.org/html/2602.12670v1), for the clean start: "The container ensures reproducibility through isolated dependencies and clean file system state."
  - [Run Claude Code programmatically](https://code.claude.com/docs/en/headless), for what loads without `--bare`: "Without it, `claude -p` discovers and loads them as an interactive session would, including anything configured in the working directory or `~/.claude`."
  - [Run Claude Code programmatically](https://code.claude.com/docs/en/headless), for the hidden list: "it doesn't get the list of available skills, including skills from an `--add-dir` folder."
  - [Run Claude Code programmatically](https://code.claude.com/docs/en/headless), for the default: "`--bare` is the recommended mode for scripted and SDK calls that don't need hooks, and will become the default for `-p` in a future release."
  - [Run Claude Code programmatically](https://code.claude.com/docs/en/headless), for hooks: "Don't use bare mode for a run that needs these hooks."
  - [Run Claude Code programmatically](https://code.claude.com/docs/en/headless), for errors: "To avoid treating an error as Claude's answer, check the `is_error` field before you use the `result` field."
- **Checked:** 2026-12-27
- **Status:** Decided, 2026-12-27: the task handles the clean start, with a temporary folder by default and a sandbox or container when the agent runs shell commands.

### What is graded, and by what?

- **Usual practice:** Use code for every check that code can make, and a model as judge only for the rest. (Established practice) Grade the result, such as the files and the final reply, rather than each step. Add one check on the steps: whether the skill was used. (Judgment)
- **When it does not fit:** Grade a step when the step is the requirement, such as "run the tests before the commit".
- **Label:** Established practice for code first, from independent sources. Judgment for result over steps and for the one step check, which rest on one publisher.
- **Sources:**
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for code first: "We recommend choosing deterministic graders where possible, LLM graders where necessary or for additional flexibility"
  - [Testing Agent Skills Systematically with Evals](https://developers.openai.com/blog/eval-skills), for code first: "They give you fast, explainable signals before you add any model-based grading."
  - [SkillsBench, version 1](https://arxiv.org/html/2602.12670v1), for why code: "reproducible pass/fail determination without LLM-as-a-judge variance"
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for result over steps: "it's often better to grade what the agent produced, not the path it took."
  - [Test plugins with evals](https://code.claude.com/docs/en/plugin-evals.md), for one check on the steps: "Give each case one grader on the result, such as the final message or a produced file, and one on the steps Claude took to produce it, such as `tool_used` or `tool_order`."
- **Checked:** 2026-12-27
- **Status:** Decided, 2026-12-27: code checks only, until judge calibration is built.

### How many cases and trials?

- **Usual practice:** Run each case more than once. (Established practice) There is no agreed number: published advice runs from 2 to 50 cases, and published work from 1 to 5 trials. (Judgment)
- **When it does not fit:** One trial is fine while fixing graders or prompts, as long as nobody draws a conclusion from it.
- **Label:** Established practice for repeating, from two independent sources. Judgment for every number, because the sources disagree. The numbers are suggestions.
- **Sources:**
  - [On Randomness in Agentic Evals](https://arxiv.org/html/2602.07150v1), for repeating: "estimate pass@1 from multiple independent runs per task, especially when measuring small improvements"
  - [Test plugins with evals](https://code.claude.com/docs/en/plugin-evals.md), for repeating, and for 3 trials: "One run of a non-deterministic agent tells you little, so each case runs three times by default."
  - [SkillsBench, version 1](https://arxiv.org/html/2602.12670v1), for 5 trials: "for each task, we average the binary reward across 5 trials"
  - [SWE-Skills-Bench](https://arxiv.org/abs/2603.15401), for 1 trial: "we run every task once without the skill and once with it"
  - [Evaluating skill output quality](https://agentskills.io/skill-creation/evaluating-skills.md), for the lowest case count: "**Start with 2-3 test cases.**"
  - [Testing Agent Skills Systematically with Evals](https://developers.openai.com/blog/eval-skills), for a middle case count: "For a single skill, a small set of 10–20 prompts is enough to surface regressions and confirm improvements early."
  - [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), for the highest case count: "In reality, 20-50 simple tasks drawn from real failures is a great start."
  - [SkillsBench](https://arxiv.org/abs/2602.12670), for a large average gain: "Curated Skills raise the average pass rate from 33.9% to 50.5%"
  - [SWE-Skills-Bench](https://arxiv.org/abs/2603.15401), for a tiny average gain: "adding skills raises the average pass ratio only from 76.6% to 76.9%"
- **Checked:** 2026-12-27
- **Status:** Decided, 2026-12-27: 10 cases with 5 trials each, starting with 3 cases and 1 trial to get the task and the checks working.

### Is the skill's cost reported beside its quality?

- **Usual practice:** Record tokens for every trial, and compare them between versions or arms. (Established practice) Report cost beside the score, and do not mix it into the score. (Judgment)
- **When it does not fit:** A triggering test, where only the first steps matter.
- **Label:** Established practice for recording and comparing tokens, from two independent sources. Judgment for keeping cost out of the score, which rests on our own reasoning.
- **Sources:**
  - [Evaluating skill output quality](https://agentskills.io/skill-creation/evaluating-skills.md), for recording and comparing: "Timing data lets you compare how much time and tokens the skill costs relative to the baseline"
  - [Testing Agent Skills Systematically with Evals](https://developers.openai.com/blog/eval-skills), for recording and comparing: "Track `usage.input_tokens` and `usage.output_tokens` to spot accidental prompt bloat and compare efficiency across versions."
- **Checked:** 2026-12-27
- **Status:** Decided, 2026-12-27: save the cost in the task output now, and leave the report unchanged.

### Which file format holds the cases?

- **Usual practice:** There is no shared standard. Two guides use a file named `evals/evals.json` with different field names for the checks, and Claude Code's plugin evals use another layout. Keep cases in the format of the tool that runs them, and convert only when there is a real file to import. (Judgment)
- **When it does not fit:** Read `evals.json` directly when many existing skills already carry one.
- **Label:** Judgment for the advice. Established practice for the mismatch, from each tool's own documentation.
- **Sources:**
  - [Test plugins with evals](https://code.claude.com/docs/en/plugin-evals.md), for the mismatch: "runs a similar comparison with its own `evals/evals.json` format, and neither tool reads the other's case files."
  - [Evaluating skill output quality](https://agentskills.io/skill-creation/evaluating-skills.md), for the field name `assertions`: "Add assertions to each test case in `evals/evals.json`"
  - [skill-creator schemas](https://github.com/anthropics/skills/blob/main/skills/skill-creator/references/schemas.md), for the field name `expectations`: "`evals[].expectations`: List of verifiable statements"
- **Checked:** 2026-12-27
- **Status:** Decided, 2026-12-27: keep the cases in the framework's own JSONL, with no `evals.json` loader.
