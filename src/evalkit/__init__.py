"""evalkit: run evaluations of LLM systems, and compare the runs.

    from evalkit import load_dataset, Runner, ExactMatch, RegexMatch

    ds = load_dataset("dataset.jsonl")
    result = Runner(my_task, [ExactMatch(), RegexMatch(r"yes|no")], concurrency=16).run(ds)
    print(result.format_summary())
"""
from .compare import Comparison, compare_runs
from .dataset import Dataset, DatasetError, DatasetStats, Example
from .judge import (
    COMPLETENESS,
    CORRECTNESS,
    RELEVANCE,
    SAFETY,
    Dimension,
    JudgeClient,
    JudgeError,
    LLMJudge,
    anthropic_judge,
)
from .loaders import (
    dataset_from_records,
    load_csv,
    load_dataset,
    load_json,
    load_jsonl,
    register_loader,
    save_jsonl,
)
from .report import render_comparison, render_run
from .runner import ExampleResult, FatalTaskError, Runner, RunResult, ScorerSummary, TaskError
from .scorers import (
    AllOf,
    AnyOf,
    Contains,
    ExactMatch,
    JSONMatch,
    OneOf,
    RegexMatch,
    Score,
    Scorer,
    ScorerError,
    score_names,
    json_field,
    score_with,
    scorer,
    strip_code_fences,
)
from .spec import Eval, SpecError, load_evals

__version__ = "0.1.0"

__all__ = [
    "Dataset", "DatasetError", "DatasetStats", "Example",
    "load_dataset", "load_json", "load_jsonl", "load_csv", "dataset_from_records", "save_jsonl",
    "register_loader",
    "LLMJudge", "Dimension", "JudgeClient", "JudgeError", "anthropic_judge",
    "CORRECTNESS", "COMPLETENESS", "RELEVANCE", "SAFETY",
    "Score", "Scorer", "ScorerError", "scorer", "score_names",
    "ExactMatch", "RegexMatch", "OneOf", "Contains", "JSONMatch", "AllOf", "AnyOf", "score_with", "json_field", "strip_code_fences",
    "Runner", "RunResult", "ExampleResult", "ScorerSummary", "TaskError", "FatalTaskError",
    "Eval", "SpecError", "load_evals",
    "Comparison", "compare_runs", "render_run", "render_comparison",
]
