"""Loaders: turn files and records into Datasets, and Datasets back into files.

Everything about storage formats lives here, so ``Dataset`` never
opens a file. Loading is strict: a bad row fails with the file and the
record or line number, not as a confusing scoring error later.

    ds = load_dataset("lines.jsonl", input_field="line", expected_field="item")
    save_jsonl(ds, "lines.normalized.jsonl")

Formats are picked by file extension. Add one with ``register_loader``:

    register_loader(".parquet", my_parquet_loader)   # (path, **options) -> Dataset
"""
from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .dataset import Dataset, DatasetError, Example

__all__ = [
    "dataset_from_records", "load_json", "load_jsonl", "load_csv", "load_dataset",
    "save_jsonl", "register_loader",
]

Loader = Callable[..., Dataset]


def dataset_from_records(
    records: Iterable[Mapping[str, Any]],
    *,
    name: str = "dataset",
    input_field: str | Sequence[str] = "input",
    expected_field: str | None = "expected",
    id_field: str | None = "id",
    metadata_field: str | None = "metadata",
    tags_field: str | None = "tags",
    source: str = "record {n}",
) -> Dataset:
    """Build a dataset from plain dicts, mapping your field names onto ``Example``.

    ``input_field`` may be a list of keys, in which case the input becomes a
    dict of those keys (useful for multi-field prompts). Every key that is not
    the id, input, expected, tags, or metadata field is folded into ``metadata``.
    Tags may be a list or a comma- or space-separated string (handy in CSV).
    Rows without an id get their position as their id. ``source`` names a row
    in error messages; ``{n}`` is its 1-based position.
    """
    input_keys = [input_field] if isinstance(input_field, str) else list(input_field)
    examples = []
    for pos, rec in enumerate(records):
        where = source.format(n=pos + 1)
        if not isinstance(rec, Mapping):
            raise DatasetError(f"{where}: expected an object, got {type(rec).__name__}")
        missing = [k for k in input_keys if k not in rec]
        if missing:
            raise DatasetError(f"{where}: missing input field(s) {missing}; keys are {sorted(rec)}")
        inp = rec[input_keys[0]] if isinstance(input_field, str) else {k: rec[k] for k in input_keys}

        raw_id = rec.get(id_field) if id_field else None
        ex_id = str(raw_id) if raw_id not in (None, "") else str(pos)

        used = set(input_keys) | {id_field, expected_field, metadata_field, tags_field}
        raw_tags = rec.get(tags_field) if tags_field else None
        if raw_tags is None or raw_tags == "":
            tags: list[str] = []
        elif isinstance(raw_tags, str):
            tags = raw_tags.replace(",", " ").split()
        elif isinstance(raw_tags, (list, tuple)):
            tags = list(raw_tags)
        else:
            raise DatasetError(f"{where}: {tags_field!r} must be a list or a string")
        meta: dict[str, Any] = {}
        if metadata_field and metadata_field in rec:
            if not isinstance(rec[metadata_field], Mapping):
                raise DatasetError(f"{where}: {metadata_field!r} must be an object")
            meta.update(rec[metadata_field])
        meta.update({k: v for k, v in rec.items() if k not in used})

        expected = rec.get(expected_field) if expected_field else None
        try:
            examples.append(Example(id=ex_id, input=inp, expected=expected, metadata=meta, tags=tags))
        except DatasetError as e:
            raise DatasetError(f"{where}: {e}") from None
    return Dataset(examples, name=name)


def load_json(path: str | Path, **options: Any) -> Dataset:
    """A JSON file holding a list of records (or ``{"examples": [...]}``)."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise DatasetError(f"{path}:{e.lineno}: invalid JSON: {e.msg}") from None
    if isinstance(data, Mapping) and "examples" in data:
        data = data["examples"]
    if not isinstance(data, list):
        raise DatasetError(f"{path}: expected a list of records at the top level")
    options.setdefault("name", path.stem)
    return dataset_from_records(data, source=f"{path} record {{n}}", **options)


def load_jsonl(path: str | Path, **options: Any) -> Dataset:
    """A JSON Lines file, one record per line. Blank lines are skipped."""
    path = Path(path)
    options.setdefault("name", path.stem)
    return dataset_from_records(_iter_jsonl(path), source=f"{path} record {{n}}", **options)


def load_csv(path: str | Path, **options: Any) -> Dataset:
    """A CSV file with a header row. All values are strings."""
    path = Path(path)
    options.setdefault("name", path.stem)
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return dataset_from_records(rows, source=f"{path} row {{n}}", **options)


_LOADERS: dict[str, Loader] = {
    ".json": load_json,
    ".jsonl": load_jsonl,
    ".ndjson": load_jsonl,
    ".csv": load_csv,
}


def register_loader(extension: str, loader: Loader) -> None:
    """Teach ``load_dataset`` a new file format, e.g. ``register_loader(".parquet", fn)``."""
    if not extension.startswith("."):
        extension = "." + extension
    _LOADERS[extension.lower()] = loader


def load_dataset(path: str | Path, **options: Any) -> Dataset:
    """Load by file extension. ``options`` are the field mappings of ``dataset_from_records``."""
    suffix = Path(path).suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        raise DatasetError(f"Unsupported dataset format {suffix!r}; use one of {sorted(_LOADERS)} "
                           "or register_loader()")
    return loader(path, **options)


def save_jsonl(dataset: Dataset, path: str | Path) -> None:
    """Write a dataset as JSON Lines in evalkit's own field layout; ``load_dataset`` reads it back."""
    with Path(path).open("w", encoding="utf-8") as f:
        for ex in dataset:
            f.write(json.dumps(ex.to_dict(), default=str) + "\n")


def _iter_jsonl(path: Path) -> Iterator[Any]:
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise DatasetError(f"{path}:{lineno}: invalid JSON: {e.msg}") from None
