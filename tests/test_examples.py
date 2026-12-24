"""The example evals run offline and give the results their documentation describes."""
from pathlib import Path

import pytest

from evalkit.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("RECIPES_OFFLINE", "1")
    monkeypatch.setenv("QA_OFFLINE", "1")


def test_the_second_recipe_parser_fixes_one_line_and_breaks_another(tmp_path, monkeypatch, capsys):
    run = ["run", str(EXAMPLES / "recipes.py"), "-q", "-o", str(tmp_path)]
    assert main(run) == 0
    assert "item   |  87.5% |  87.5% |    7/8    | 0" in capsys.readouterr().out
    monkeypatch.setenv("RECIPES_STUB", "v2")
    assert main([*run, "--fail-on-regression"]) == 1
    out, err = capsys.readouterr()
    assert "item   |  87.5% |  87.5% |    7/8    | 0" in out
    assert ": 1 improved, 1 regressed" in out
    assert "FAIL recipes: 1 case(s) regressed against " in err
    report = max((tmp_path / "recipes").iterdir()).joinpath("report.md").read_text(encoding="utf-8")
    regressions, improvements = report.split("## Regressions (1)")[1].split("## Improvements (1)")
    assert "| `olive-oil` | item |" in regressions and "| `eggs` | item |" in improvements


def test_the_judged_example_runs(tmp_path, capsys):
    assert main(["run", str(EXAMPLES / "qa_judge.py"), "-q", "-o", str(tmp_path)]) == 0
    assert "correctness  |  87.5% |  83.3% |    5/6    | 0" in capsys.readouterr().out
