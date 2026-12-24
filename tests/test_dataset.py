import json
from pathlib import Path

import pytest

from evalkit import (Dataset, DatasetError, Example, dataset_from_records, load_dataset, load_json,
                     register_loader, save_jsonl)


def write(path, text):
    path.write_text(text)
    return path


def test_from_records_maps_fields_and_folds_extras_into_metadata():
    ds = dataset_from_records(
        [{"line": "3 eggs", "item": "eggs", "aisle": "dairy"}],
        input_field="line", expected_field="item")
    ex = ds[0]
    assert ex.id == "0" and ex.input == "3 eggs" and ex.expected == "eggs"
    assert ex.metadata == {"aisle": "dairy"}


def test_multi_field_input_becomes_dict():
    ds = dataset_from_records([{"q": "a", "ctx": "b", "expected": "c"}], input_field=["q", "ctx"])
    assert ds[0].input == {"q": "a", "ctx": "b"}


def test_missing_input_field_names_the_record(tmp_path):
    p = write(tmp_path / "d.json", json.dumps([{"input": "ok"}, {"text": "bad"}]))
    with pytest.raises(DatasetError, match=r"d.json record 2: missing input"):
        load_json(p)


def test_duplicate_ids_rejected():
    with pytest.raises(DatasetError, match="Duplicate example id 'a'"):
        dataset_from_records([{"id": "a", "input": 1}, {"id": "a", "input": 2}])


def test_jsonl_reports_line_of_bad_json(tmp_path):
    p = write(tmp_path / "d.jsonl", '{"input": 1}\n\n{"input": 2\n')
    with pytest.raises(DatasetError, match=r"d.jsonl:3: invalid JSON"):
        load_dataset(p)


def test_load_dispatches_on_extension(tmp_path):
    write(tmp_path / "a.jsonl", '{"id": "x", "input": "1", "expected": "2"}\n')
    write(tmp_path / "b.csv", "id,input,expected,tag\nx,1,2,t\n")
    write(tmp_path / "c.json", json.dumps({"examples": [{"id": "x", "input": "1", "expected": "2"}]}))
    for name in ["a.jsonl", "b.csv", "c.json"]:
        ds = load_dataset(tmp_path / name)
        assert ds.get("x").expected == "2"
        assert ds.name == name.split(".")[0]
    assert load_dataset(tmp_path / "b.csv")[0].metadata == {"tag": "t"}
    with pytest.raises(DatasetError, match="Unsupported"):
        load_dataset(tmp_path / "x.parquet")


def test_examples_are_immutable():
    ex = Example(id="a", input="x", metadata={"k": 1})
    with pytest.raises(Exception):
        ex.input = "y"
    with pytest.raises(TypeError):
        ex.metadata["k"] = 2


@pytest.fixture
def big():
    return dataset_from_records(
        [{"input": i, "expected": i, "split": "a" if i % 2 else "b"} for i in range(100)])


def test_where_filter_and_slices(big):
    assert len(big.where(split="a")) == 50
    assert len(big.where(split=["a", "b"])) == 100
    assert len(big.filter(lambda e: e.input < 10)) == 10
    assert isinstance(big[:5], Dataset) and len(big[:5]) == 5


def test_sample_and_split_are_reproducible_and_disjoint(big):
    assert [e.id for e in big.sample(10, seed=1)] == [e.id for e in big.sample(10, seed=1)]
    assert [e.id for e in big.sample(10, seed=1)] != [e.id for e in big.sample(10, seed=2)]
    a, b = big.split(0.2)
    assert len(a) == 20 and len(b) == 80
    assert not {e.id for e in a} & {e.id for e in b}


def test_fingerprint_tracks_content(big, tmp_path):
    assert big.fingerprint == big[:].fingerprint
    assert big.fingerprint != big[:99].fingerprint
    save_jsonl(big, tmp_path / "rt.jsonl")
    assert load_dataset(tmp_path / "rt.jsonl").fingerprint == big.fingerprint


def test_dataset_module_has_no_file_io():
    import evalkit.dataset as mod
    src = Path(mod.__file__).read_text()
    assert "open(" not in src and "csv" not in src
    assert not hasattr(Dataset, "load") and not hasattr(Dataset, "to_jsonl")


def test_register_loader_adds_a_format(tmp_path):
    p = tmp_path / "cases.tsv"
    p.write_text("input\texpected\nhi\tbye\n")

    def load_tsv(path, **options):
        rows = [dict(zip(["input", "expected"], line.split("\t")))
                for line in path.read_text().splitlines()[1:]]
        return dataset_from_records(rows, name=path.stem, **options)

    register_loader("tsv", load_tsv)
    assert load_dataset(p)[0].expected == "bye"
