"""Scorers: the ``Scorer`` protocol, the ``Score`` result, and built-in scorers.

A scorer is anything with a ``name`` and a ``score(example, output)`` method
that returns a ``Score`` (or an awaitable of one, for LLM-as-judge scorers).
Scorers are independent of each other and of the task, so one run can apply
any number of them to the same outputs.

Most scorers are two steps: pull the value to judge out of the raw output, then
compare. Most built-ins take an optional ``extract`` callable for the first step, so
"exact match on the JSON field" is ``ExactMatch(extract=json_field("item"))``
rather than a new scorer.
"""
from __future__ import annotations

import inspect
import json
import re
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .dataset import Example

__all__ = [
    "Score", "Scorer", "scorer", "ScorerError", "score_names",
    "ExactMatch", "RegexMatch", "Contains", "OneOf", "JSONMatch",
    "json_field", "strip_code_fences",
]


class ScorerError(ValueError):
    """Raised when a scorer returns something that is not a valid score."""


@dataclass(frozen=True)
class Score:
    """The verdict of one scorer on one example.

    ``value`` is a number in [0, 1]. ``passed`` is the binary verdict used for
    pass rates; by default it is ``value >= 1``, so partial credit counts as a
    fail unless a scorer sets a threshold. ``reason`` should say why, in a
    sentence a person can act on. ``error`` is set when the scorer itself
    crashed, which is different from the output being wrong; with value 0 it
    means there is no score. A score can also carry ``error`` and a real value:
    a judge whose samples partly failed keeps the average of the good ones.
    """

    name: str
    value: float
    passed: bool | None = None
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.value, bool):
            object.__setattr__(self, "value", float(self.value))
        if not isinstance(self.value, (int, float)) or not 0.0 <= self.value <= 1.0:
            raise ScorerError(f"Score {self.name!r}: value must be in [0, 1], got {self.value!r}")
        object.__setattr__(self, "value", float(self.value))
        if self.passed is None:
            object.__setattr__(self, "passed", self.value >= 1.0)

    @classmethod
    def failed(cls, name: str, error: str) -> Score:
        """A zero score recording that scoring could not happen."""
        return cls(name=name, value=0.0, passed=False, reason=error, error=error)

    def to_dict(self) -> dict[str, Any]:
        d = {"name": self.name, "value": self.value, "passed": self.passed, "reason": self.reason}
        if self.metadata:
            d["metadata"] = self.metadata
        if self.error:
            d["error"] = self.error
        return d


@runtime_checkable
class Scorer(Protocol):
    """Anything that can judge one output.

    ``score`` may be a plain method or ``async def``; the runner handles both.
    Sync scorers run in a worker thread unless they set ``blocking = False``
    (cheap, pure-CPU checks), in which case they run inline. Implementations
    must be safe to call concurrently.

    Multi-dimensional scorers: a scorer that judges several qualities at once
    (an LLM judge scoring correctness, completeness and safety in one call)
    declares them in an optional ``names`` attribute and returns one ``Score``
    per name, as a list or a ``{name: Score}`` dict. Each name then behaves like
    its own scorer in summaries, thresholds, comparisons and reports. Names
    listed in an optional ``derived_names`` (a summary of the others, such as
    a judge's overall score) are left out of the case's average score.
    """

    name: str

    def score(self, example: Example, output: Any) -> Score | Awaitable[Score]: ...


def score_names(scorer: Any) -> list[str]:
    """The score names a scorer produces: its ``names`` if it declares them, else ``[name]``."""
    names = getattr(scorer, "names", None)
    return list(names) if names else [scorer.name]


# ---- function-based scorers ------------------------------------------------

ScoreLike = Score | bool | float | int | tuple[Any, str]


def _coerce(name: str, result: ScoreLike) -> Score:
    if isinstance(result, Score):
        return result
    if isinstance(result, tuple) and len(result) == 2:
        value, reason = result
        return Score(name=name, value=float(value), reason=str(reason))
    if isinstance(result, (bool, int, float)):
        return Score(name=name, value=float(result))
    raise ScorerError(
        f"Scorer {name!r} returned {type(result).__name__}; "
        "return a Score, bool, number in [0, 1], or (value, reason)")


class _FunctionScorer:
    def __init__(self, fn: Callable[..., Any], name: str, blocking: bool | None = None) -> None:
        self.fn = fn
        self.name = name
        self._is_async = inspect.iscoroutinefunction(fn)
        # Async functions return a coroutine without blocking; sync ones go to a
        # thread unless declared cheap with blocking=False.
        self.blocking = False if self._is_async else (True if blocking is None else blocking)

    def score(self, example: Example, output: Any) -> Score | Awaitable[Score]:
        if self._is_async:
            async def run() -> Score:
                return _coerce(self.name, await self.fn(example, output))
            return run()
        return _coerce(self.name, self.fn(example, output))

    def __repr__(self) -> str:
        return f"scorer({self.name!r})"


def scorer(fn: Callable[..., Any] | None = None, *, name: str | None = None,
           blocking: bool | None = None) -> Any:
    """Turn a function ``(example, output) -> bool | float | (value, reason) | Score`` into a Scorer.

    Works as ``@scorer`` or ``@scorer(name="...", blocking=False)``, on sync or
    async functions. Pass ``blocking=False`` for cheap sync checks so the runner
    calls them inline rather than in a thread.
    """
    def wrap(f: Callable[..., Any]) -> _FunctionScorer:
        return _FunctionScorer(f, name or f.__name__, blocking)
    return wrap(fn) if fn is not None else wrap


# ---- extractors ------------------------------------------------------------

def strip_code_fences(text: str) -> str:
    """Remove a surrounding ```lang ... ``` fence, if there is one."""
    m = re.fullmatch(r"\s*```[\w-]*\s*\n?(.*?)\n?\s*```\s*", text, flags=re.DOTALL)
    return m.group(1) if m else text


def json_field(key: str, *, tolerate_fences: bool = True) -> Callable[[Any], Any]:
    """Extractor that parses JSON output and returns ``obj[key]``, or None if it can't."""
    def extract(output: Any) -> Any:
        if isinstance(output, dict):
            return output.get(key)
        text = str(output)
        if tolerate_fences:
            text = strip_code_fences(text)
        try:
            obj = json.loads(text)
        except (ValueError, TypeError):
            return None
        return obj.get(key) if isinstance(obj, dict) else None
    extract.__name__ = f"json_field({key!r})"
    return extract


Extractor = Callable[[Any], Any]


def _apply(extract: Extractor | None, output: Any) -> Any:
    return extract(output) if extract else output


# ---- built-in scorers ------------------------------------------------------

class ExactMatch:
    """Pass when the (extracted) output equals ``example.expected``.

    By default strings are compared after trimming whitespace and lowercasing;
    pass ``normalize=None`` for a byte-exact comparison.
    """

    blocking = False  # pure CPU and fast: the runner calls it inline

    def __init__(self, *, name: str = "exact_match", extract: Extractor | None = None,
                 normalize: Callable[[str], str] | None = lambda s: s.strip().lower()) -> None:
        self.name = name
        self.extract = extract
        self.normalize = normalize

    def _norm(self, v: Any) -> Any:
        return self.normalize(v) if self.normalize and isinstance(v, str) else v

    def score(self, example: Example, output: Any) -> Score:
        if example.expected is None:
            return Score.failed(self.name, f"example {example.id!r} has no expected value")
        got = _apply(self.extract, output)
        ok = self._norm(got) == self._norm(example.expected)
        reason = "" if ok else f"expected {example.expected!r}, got {got!r}"
        return Score(self.name, float(ok), reason=reason)


class RegexMatch:
    """Pass when the output fully matches a pattern. Needs no expected value.

    Uses ``fullmatch``: in Python ``$`` also matches before a trailing newline,
    so ``"yes\\n"`` would slip past ``^yes$`` with ``re.match``.
    """

    blocking = False  # pure CPU and fast: the runner calls it inline

    def __init__(self, pattern: str | re.Pattern[str], *, name: str = "regex_match",
                 extract: Extractor | None = None) -> None:
        self.name = name
        self.pattern = re.compile(pattern) if isinstance(pattern, str) else pattern
        self.extract = extract

    def score(self, example: Example, output: Any) -> Score:
        text = _apply(self.extract, output)
        if not isinstance(text, str):
            return Score(self.name, 0.0, reason=f"output is {type(text).__name__}, not str")
        ok = self.pattern.fullmatch(text) is not None
        return Score(self.name, float(ok),
                     reason="" if ok else f"{text!r} does not match /{self.pattern.pattern}/")


class OneOf:
    """Pass when the output is exactly one of an allowed set of values (e.g. labels)."""

    blocking = False  # pure CPU and fast: the runner calls it inline

    def __init__(self, allowed: Collection[Any], *, name: str = "one_of",
                 extract: Extractor | None = None) -> None:
        self.name = name
        self.allowed = frozenset(allowed)
        self.extract = extract

    def score(self, example: Example, output: Any) -> Score:
        got = _apply(self.extract, output)
        try:
            ok = got in self.allowed
        except TypeError:  # unhashable
            ok = False
        return Score(self.name, float(ok),
                     reason="" if ok else f"{got!r} is not one of {sorted(map(repr, self.allowed))}")


class Contains:
    """Pass when the output contains ``example.expected`` (or a fixed ``needle``)."""

    blocking = False  # pure CPU and fast: the runner calls it inline

    def __init__(self, needle: str | None = None, *, name: str = "contains",
                 case_sensitive: bool = False, extract: Extractor | None = None) -> None:
        self.name = name
        self.needle = needle
        self.case_sensitive = case_sensitive
        self.extract = extract

    def score(self, example: Example, output: Any) -> Score:
        needle = self.needle if self.needle is not None else example.expected
        if needle is None:
            return Score.failed(self.name, "no needle and example has no expected value")
        hay, needle = str(_apply(self.extract, output)), str(needle)
        if not self.case_sensitive:
            hay, needle = hay.lower(), needle.lower()
        ok = needle in hay
        return Score(self.name, float(ok), reason="" if ok else f"{needle!r} not found in output")


class JSONMatch:
    """Strict JSON format check: output is a JSON object with exactly ``keys``.

    ``allowed`` optionally restricts values per key. Leading or trailing
    whitespace fails, since a strict consumer would see it.
    """

    blocking = False  # pure CPU and fast: the runner calls it inline

    def __init__(self, keys: Collection[str], *, allowed: dict[str, Collection[Any]] | None = None,
                 name: str = "json_format") -> None:
        self.name = name
        self.keys = frozenset(keys)
        self.allowed = {k: frozenset(v) for k, v in (allowed or {}).items()}

    def score(self, example: Example, output: Any) -> Score:
        if not isinstance(output, str):
            return Score(self.name, 0.0, reason=f"output is {type(output).__name__}, not str")
        if output != output.strip():
            return Score(self.name, 0.0, reason="surrounding whitespace")
        try:
            obj = json.loads(output)
        except ValueError as e:
            return Score(self.name, 0.0, reason=f"invalid JSON: {e}")
        if not isinstance(obj, dict):
            return Score(self.name, 0.0, reason=f"JSON {type(obj).__name__}, not object")
        if set(obj) != self.keys:
            return Score(self.name, 0.0, reason=f"keys {sorted(obj)} != {sorted(self.keys)}")
        for k, values in self.allowed.items():
            try:
                bad = obj[k] not in values
            except TypeError:
                bad = True
            if bad:
                return Score(self.name, 0.0, reason=f"{k}={obj[k]!r} not allowed")
        return Score(self.name, 1.0)


# ---- composing scorers -----------------------------------------------------

async def score_with(scorer: Any, example: Example, output: Any) -> Score:
    """Run one single-score scorer, sync or async, and return its Score.

    Sync scorers that may block run in a worker thread, as in the runner.
    """
    import asyncio

    if inspect.iscoroutinefunction(scorer.score) or getattr(scorer, "blocking", True) is False:
        result = scorer.score(example, output)
    else:
        result = await asyncio.to_thread(scorer.score, example, output)
    if inspect.isawaitable(result):
        result = await result
    if not isinstance(result, Score):
        raise ScorerError(f"{scorer.name!r} returned {type(result).__name__}, not Score")
    return result


class _Composite:
    """Shared plumbing for scorers built from child scorers."""

    def __init__(self, scorers: Sequence[Any], name: str) -> None:
        if len(scorers) < 2:
            raise ValueError(f"{type(self).__name__} needs at least two scorers")
        for s in scorers:
            if getattr(s, "names", None) and list(s.names) != [s.name]:
                raise ValueError(f"{s.name!r} produces several scores; compose single-score scorers")
        self.scorers = list(scorers)
        self.name = name

    async def _children(self, example: Example, output: Any) -> list[Score]:
        import asyncio
        return list(await asyncio.gather(*(score_with(s, example, output) for s in self.scorers)))

    @staticmethod
    def _detail(children: list[Score]) -> dict[str, Any]:
        return {"children": {c.name: {"value": c.value, "passed": c.passed} for c in children}}


class AllOf(_Composite):
    """Passes only when every child scorer passes. Value is the lowest child value.

    ``AllOf([Contains(), RegexMatch(r".{1,80}")])`` requires the expected text
    *and* a short answer on one line. The reason lists every child that failed.
    """

    def __init__(self, scorers: Sequence[Any], *, name: str = "all_of") -> None:
        super().__init__(scorers, name)

    async def score(self, example: Example, output: Any) -> Score:
        children = await self._children(example, output)
        failed = [c for c in children if not c.passed]
        reason = "; ".join(f"{c.name}: {c.reason or 'failed'}" for c in failed)
        return Score(self.name, min(c.value for c in children), passed=not failed,
                     reason=reason, metadata=self._detail(children))


class AnyOf(_Composite):
    """Passes when at least one child scorer passes. Value is the highest child value."""

    def __init__(self, scorers: Sequence[Any], *, name: str = "any_of") -> None:
        super().__init__(scorers, name)

    async def score(self, example: Example, output: Any) -> Score:
        children = await self._children(example, output)
        ok = any(c.passed for c in children)
        reason = "" if ok else "; ".join(f"{c.name}: {c.reason or 'failed'}" for c in children)
        return Score(self.name, max(c.value for c in children), passed=ok,
                     reason=reason, metadata=self._detail(children))
