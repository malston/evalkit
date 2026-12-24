import json
import textwrap

import pytest

from evalkit import (Dataset, DatasetError, Eval, ExactMatch, Example, Runner, RunResult, SpecError,
                     dataset_from_records, load_dataset, render_run, save_jsonl)
from evalkit.cli import main

ROWS = [
    {"id": "c1", "input": "1", "expected": "1", "tags": ["quick", "dates"]},
    {"id": "c2", "input": "2", "expected": "2", "tags": ["quick"]},
    {"id": "r1", "input": "3", "expected": "3", "tags": ["dates", "names"]},
    {"id": "h1", "input": "4", "expected": "4", "tags": ["long", "slow"]},
    {"id": "e1", "input": "5", "expected": "5", "tags": ["short"]},
    {"id": "u1", "input": "6", "expected": "6"},
]


@pytest.fixture
def ds():
    return dataset_from_records(ROWS, name="support")


def test_tagged_untagged_and_counts(ds):
    assert [e.id for e in ds.tagged("quick")] == ["c1", "c2"]
    assert [e.id for e in ds.tagged("quick", "dates")] == ["c1", "c2", "r1"]
    assert [e.id for e in ds.tagged("quick", "dates", match="all")] == ["c1"]
    assert [e.id for e in ds.untagged("slow")] == ["c1", "c2", "r1", "e1", "u1"]
    assert ds.tagged() is ds
    assert ds.tag_counts == {"quick": 2, "dates": 2, "short": 1, "names": 1,
                             "long": 1, "slow": 1}
    assert ds.get("c1").tags == frozenset({"quick", "dates"})
    assert "tags" not in ds.get("c1").metadata


def test_tags_from_csv_strings_and_validation(tmp_path):
    p = tmp_path / "cases.csv"
    p.write_text('id,input,expected,tags\na,1,1,"quick, dates"\nb,2,2,long names\nc,3,3,\n')
    ds = load_dataset(p)
    assert ds.get("a").tags == {"quick", "dates"}
    assert ds.get("b").tags == {"long", "names"}
    assert ds.get("c").tags == frozenset()
    with pytest.raises(DatasetError, match="invalid tag"):
        Example(id="x", input=1, tags=["has space"])
    with pytest.raises(DatasetError, match="must be a list or a string"):
        dataset_from_records([{"input": 1, "tags": 5}])


def test_tags_round_trip_and_untagged_fingerprint_unchanged(ds, tmp_path):
    save_jsonl(ds, tmp_path / "rt.jsonl")
    assert load_dataset(tmp_path / "rt.jsonl").fingerprint == ds.fingerprint
    plain = Dataset([Example(id="a", input=1)])
    assert "tags" not in plain[0].to_dict()


def test_results_by_tag_and_report(ds, tmp_path):
    res = Runner(lambda x: "wrong" if x in ("1", "4") else x, ExactMatch()).run(ds)
    by = res.by_tag()
    assert by["quick"]["exact_match"].pass_rate == 0.5
    assert by["dates"]["exact_match"].pass_rate == 0.5
    assert by["short"]["exact_match"].pass_rate == 1.0
    report = render_run(res)
    assert "## By tag" in report and "| quick | 2 | 50.0% |" in report
    loaded = RunResult.load(res.save(tmp_path))
    assert loaded.results[0].example.tags == {"quick", "dates"}


SPEC = '''
import os
from evalkit import Eval, ExactMatch

def task(x):
    return "wrong" if x in os.environ.get("BREAK", "").split(",") else x

support = Eval(name="support", dataset="cases.jsonl", task=task, scorers=[ExactMatch()],
               subsets={"smoke": ["quick"], "dev": {"tags": ["dates"], "exclude_tags": ["slow"]}})
'''


@pytest.fixture
def spec(tmp_path, monkeypatch):
    (tmp_path / "cases.jsonl").write_text("\n".join(json.dumps(r) for r in ROWS))
    (tmp_path / "spec.py").write_text(textwrap.dedent(SPEC))
    monkeypatch.chdir(tmp_path)
    return str(tmp_path / "spec.py")


def test_cli_tag_and_subset_selection(spec, capsys):
    assert main(["run", spec, "--tag", "quick", "-q"]) == 0
    out = capsys.readouterr().out
    assert "Selection: tagged quick (2 cases)" in out and "(2 examples" in out
    assert main(["run", spec, "--subset", "dev", "-q", "--no-baseline"]) == 0
    assert "Selection: subset dev, tagged dates, not slow (2 cases)" in capsys.readouterr().out
    assert main(["run", spec, "-t", "quick", "-t", "dates", "--all-tags", "-q"]) == 0
    assert "tagged dates and quick (1 cases)" in capsys.readouterr().out
    assert main(["run", spec, "-x", "slow", "-x", "long", "-q"]) == 0
    assert "not long or slow (5 cases)" in capsys.readouterr().out


def test_cli_baseline_matches_the_same_selection(spec, monkeypatch, capsys):
    assert main(["run", spec, "-q"]) == 0                        # full suite
    assert main(["run", spec, "--tag", "quick", "-q"]) == 0   # first smoke run: no smoke baseline yet
    assert "now the baseline" in capsys.readouterr().out
    monkeypatch.setenv("BREAK", "2")
    assert main(["run", spec, "--tag", "quick", "-q", "--fail-on-regression"]) == 1
    out = capsys.readouterr().out
    assert "0 improved, 1 regressed" in out
    runs = sorted((p for p in (__import__("pathlib").Path("runs/support")).iterdir()))
    report = (runs[-1] / "report.md").read_text()
    assert "| selection | tagged quick | tagged quick |" in report
    assert "| quick | 2 | 50.0% (−50.0) |" in report
    assert main(["run", spec, "-q"]) == 0  # full run compares with the earlier full run, not smoke
    assert "vs " + runs[0].name in capsys.readouterr().out


def test_cli_selection_errors(spec, capsys):
    assert main(["run", spec, "--tag", "qiuck"]) == 2
    err = capsys.readouterr().err
    assert "no cases are tagged qiuck" in err and "quick (2)" in err
    assert main(["run", spec, "--subset", "nightly"]) == 2
    assert "no subset 'nightly' (have: smoke, dev)" in capsys.readouterr().err
    assert main(["run", spec, "-t", "short", "-t", "long", "--all-tags"]) == 2
    assert "matches no cases" in capsys.readouterr().err
    with pytest.raises(SpecError, match="subset 'bad'"):
        Eval(name="x", dataset=Dataset([]), task=str, scorers=[ExactMatch()], subsets={"bad": 3})


@pytest.mark.parametrize("key", ["tags", "exclude_tags"])
def test_a_bare_string_subset_tag_is_rejected_with_the_list_form(key):
    with pytest.raises(SpecError) as exc:
        Eval(name="x", dataset=Dataset([]), task=str, scorers=[ExactMatch()],
             subsets={"smoke": {key: "quick"}})
    assert "subset 'smoke'" in str(exc.value) and f'{{"{key}": ["quick"]}}' in str(exc.value)
    for tags in (["quick"], ("quick",)):
        ev = Eval(name="x", dataset=Dataset([]), task=str, scorers=[ExactMatch()],
                  subsets={"smoke": {key: tags}})
        assert list(ev.subsets["smoke"][key]) == ["quick"]


def test_cli_list_shows_tags_and_subsets(spec, capsys):
    assert main(["list", spec]) == 0
    out = capsys.readouterr().out
    assert "cases: 6; tags: dates (2), quick (2)" in out
    assert "subset smoke: tagged quick" in out
    assert "subset dev: tagged dates, not slow" in out
