"""Datasets: the cases of an evaluation.

A ``Dataset`` is an immutable, ordered collection of ``Example`` objects with
unique ids and a content fingerprint, plus ways to select from it (filter,
metadata match, seeded sample and split). Reading and writing files lives in
``evalkit.loaders``, so a new format never touches this module.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, overload

__all__ = ["DatasetError", "Example", "Dataset", "DatasetStats"]


class DatasetError(ValueError):
    """Raised when a dataset cannot be loaded or fails validation."""


def refused_by_json(value: Any, **options: Any) -> bool:
    """Whether ``value`` can't be written as JSON and read back, also when ``str`` stands in for its objects."""
    try:
        json.loads(json.dumps(value, default=str, **options))
        return False
    except Exception:  # the text of an object can fail in any way
        return True


def as_text(value: Any) -> str:
    """The text that is saved for a value that JSON refuses."""
    try:
        return repr(value)
    except Exception:
        return f"<{type(value).__name__} that can't be shown as text>"


def writable(value: Any, **options: Any) -> Any:
    """``value``, or its text when JSON refuses it."""
    return as_text(value) if refused_by_json(value, **options) else value


def writable_dict(values: Any, **options: Any) -> Any:
    """``values``, with text only for the keys and the values that JSON refuses."""
    if not isinstance(values, dict) or not refused_by_json(values, **options):
        return writable(values, **options)
    return {k if isinstance(k, str) else as_text(k): writable(v, **options) for k, v in values.items()}


@dataclass(frozen=True)
class Example:
    """One evaluation case.

    ``input`` is what the task under test receives. ``expected`` is the
    reference answer, if any (some scorers, such as format checks, do not need
    one). ``tags`` are labels for choosing which cases to run ("quick",
    "slow", "dates"); see ``Dataset.tagged``. ``metadata``
    carries anything else (source, difficulty, ...) and is what
    ``Dataset.where`` filters on.
    """

    id: str
    input: Any
    expected: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    tags: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise DatasetError(f"Example id must be a non-empty string, got {self.id!r}")
        # Freeze metadata so an example can't be mutated mid-run by a task or scorer.
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        tags = [self.tags] if isinstance(self.tags, str) else list(self.tags)
        for tag in tags:
            if not _valid_tag(tag):
                raise DatasetError(f"Example {self.id!r}: invalid tag {tag!r} (tags are non-empty "
                                   "strings without spaces or commas)")
        object.__setattr__(self, "tags", frozenset(tags))

    def to_dict(self) -> dict[str, Any]:
        d = {"id": self.id, "input": self.input, "expected": self.expected,
             "metadata": dict(self.metadata)}
        if self.tags:  # omitted when empty, so untagged datasets keep their fingerprint
            d["tags"] = sorted(self.tags)
        return d


@dataclass(frozen=True)
class DatasetStats:
    """A summary of what a dataset holds. ``print(ds.stats())`` shows it as text."""

    name: str
    n: int
    n_with_expected: int
    tags: Mapping[str, int]
    n_untagged: int
    metadata_keys: Mapping[str, int]
    input_types: Mapping[str, int]

    def __str__(self) -> str:
        def counts(d: Mapping[str, int]) -> str:
            return ", ".join(f"{k} ({v})" for k, v in d.items()) or "none"
        return "\n".join([
            f"Dataset {self.name!r}: {self.n} cases",
            f"  with expected answer: {self.n_with_expected}",
            f"  tags: {counts(self.tags)}; untagged: {self.n_untagged}",
            f"  metadata keys: {counts(self.metadata_keys)}",
            f"  input types: {counts(self.input_types)}",
        ])


def _ranked(counts: dict[str, int]) -> dict[str, int]:
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


class Dataset(Sequence[Example]):
    """An immutable, ordered collection of examples with unique ids."""

    def __init__(self, examples: Iterable[Example], name: str = "dataset") -> None:
        self._examples: tuple[Example, ...] = tuple(examples)
        self.name = name
        seen: dict[str, int] = {}
        for i, ex in enumerate(self._examples):
            if not isinstance(ex, Example):
                raise DatasetError(f"Item {i} is {type(ex).__name__}, not Example")
            if ex.id in seen:
                raise DatasetError(
                    f"Duplicate example id {ex.id!r} at positions {seen[ex.id]} and {i}")
            seen[ex.id] = i
        self._index = seen

    # ---- sequence protocol -------------------------------------------

    def __len__(self) -> int:
        return len(self._examples)

    def __iter__(self) -> Iterator[Example]:
        return iter(self._examples)

    @overload
    def __getitem__(self, i: int) -> Example: ...
    @overload
    def __getitem__(self, i: slice) -> Dataset: ...
    def __getitem__(self, i: int | slice) -> Example | Dataset:
        if isinstance(i, slice):
            return Dataset(self._examples[i], name=self.name)
        return self._examples[i]

    def __repr__(self) -> str:
        return f"Dataset(name={self.name!r}, n={len(self)}, fingerprint={self.fingerprint[:12]!r})"

    def get(self, example_id: str) -> Example:
        """Look up an example by id."""
        try:
            return self._examples[self._index[example_id]]
        except KeyError:
            raise KeyError(f"No example with id {example_id!r} in {self.name!r}") from None

    # ---- slicing -----------------------------------------------------

    def filter(self, predicate: Callable[[Example], bool]) -> Dataset:
        return Dataset((ex for ex in self if predicate(ex)), name=self.name)

    def where(self, **metadata: Any) -> Dataset:
        """Keep examples whose metadata matches every given key/value.

        A value may be a collection (list/tuple/set) to match any of several values.
        """
        def match(ex: Example) -> bool:
            for k, v in metadata.items():
                actual = ex.metadata.get(k)
                if isinstance(v, (list, tuple, set, frozenset)):
                    if actual not in v:
                        return False
                elif actual != v:
                    return False
            return True
        return self.filter(match)

    def tagged(self, *tags: str, match: str = "any") -> Dataset:
        """Keep examples carrying any (default) or all (``match="all"``) of ``tags``.

        ``ds.tagged("names", "dates")`` keeps the cases with either tag, and with
        ``match="all"`` only those with both.
        """
        if match not in ("any", "all"):
            raise ValueError("match must be 'any' or 'all'")
        wanted = set(tags)
        if not wanted:
            return self
        if match == "all":
            return self.filter(lambda ex: wanted <= ex.tags)
        return self.filter(lambda ex: bool(wanted & ex.tags))

    def untagged(self, *tags: str) -> Dataset:
        """Drop examples carrying any of ``tags``, e.g. ``ds.untagged("slow")``."""
        unwanted = set(tags)
        return self.filter(lambda ex: not unwanted & ex.tags)

    @property
    def tag_counts(self) -> dict[str, int]:
        """How many examples carry each tag, most common first."""
        counts: dict[str, int] = {}
        for ex in self._examples:
            for tag in ex.tags:
                counts[tag] = counts.get(tag, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def stats(self) -> DatasetStats:
        """Counts of cases, expected answers, tags, metadata keys and input types."""
        meta: dict[str, int] = {}
        types: dict[str, int] = {}
        for ex in self._examples:
            for k in ex.metadata:
                meta[k] = meta.get(k, 0) + 1
            t = type(ex.input).__name__
            types[t] = types.get(t, 0) + 1
        return DatasetStats(
            name=self.name, n=len(self),
            n_with_expected=sum(ex.expected is not None for ex in self._examples),
            tags=self.tag_counts, n_untagged=sum(not ex.tags for ex in self._examples),
            metadata_keys=_ranked(meta), input_types=_ranked(types))

    def sample(self, n: int, *, seed: int = 0) -> Dataset:
        """A reproducible random subset of ``n`` examples, kept in original order."""
        if n >= len(self):
            return self
        picked = set(random.Random(seed).sample(range(len(self)), n))
        return Dataset((ex for i, ex in enumerate(self) if i in picked), name=self.name)

    def shuffle(self, *, seed: int = 0) -> Dataset:
        items = list(self._examples)
        random.Random(seed).shuffle(items)
        return Dataset(items, name=self.name)

    def split(self, fraction: float, *, seed: int = 0) -> tuple[Dataset, Dataset]:
        """Split into two disjoint datasets, e.g. ``dev, test = ds.split(0.2)``."""
        if not 0 < fraction < 1:
            raise ValueError("fraction must be between 0 and 1")
        first = self.sample(round(len(self) * fraction), seed=seed)
        rest = self.filter(lambda ex: ex.id not in first._index)
        return first, rest

    # ---- identity ----------------------------------------------------

    @property
    def fingerprint(self) -> str:
        """SHA-256 over the examples' content, so a run can record exactly what it scored."""
        h = hashlib.sha256()
        for ex in self._examples:
            row = ex.to_dict()
            try:
                text = json.dumps(row, sort_keys=True, default=str)
            except Exception:  # see refused_by_json
                row = {name: writable_dict(value, sort_keys=True) for name, value in row.items()}
                text = json.dumps(row, sort_keys=True, default=str)
            h.update(text.encode() + b"\n")
        return h.hexdigest()


def _valid_tag(tag: Any) -> bool:
    return isinstance(tag, str) and bool(tag) and not any(c.isspace() or c == "," for c in tag)
