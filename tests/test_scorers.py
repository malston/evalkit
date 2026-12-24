import asyncio

import pytest

from evalkit import (Contains, ExactMatch, Example, JSONMatch, OneOf, RegexMatch, Score,
                     Scorer, ScorerError, json_field, scorer, strip_code_fences)

EX = Example(id="1", input="text", expected="flour")


def test_score_validates_and_defaults_passed():
    assert Score("s", True).value == 1.0 and Score("s", 1).passed
    assert Score("s", 0.7).passed is False
    assert Score("s", 0.7, passed=True).passed
    with pytest.raises(ScorerError):
        Score("s", 1.5)


def test_builtins_satisfy_protocol():
    for s in [ExactMatch(), RegexMatch("x"), OneOf(["a"]), Contains("a"), JSONMatch(["a"])]:
        assert isinstance(s, Scorer)


def test_exact_match_normalizes_by_default():
    assert ExactMatch().score(EX, " Flour\n").passed
    assert not ExactMatch(normalize=None).score(EX, "Flour").passed
    s = ExactMatch().score(EX, "salt")
    assert not s.passed and "expected 'flour'" in s.reason
    assert ExactMatch().score(Example(id="x", input=""), "a").error


def test_regex_uses_fullmatch_so_trailing_newline_fails():
    fmt = RegexMatch(r"flour|salt|eggs")
    assert fmt.score(EX, "flour").passed
    assert not fmt.score(EX, "flour\n").passed
    assert not fmt.score(EX, "Flour").passed


def test_json_field_extractor_with_exact_match():
    sc = ExactMatch(extract=json_field("item"))
    assert sc.score(EX, '{"item": "flour"}').passed
    assert sc.score(EX, '```json\n{"item": "flour"}\n```').passed
    assert not sc.score(EX, "not json").passed
    assert strip_code_fences("```\nx\n```") == "x"


def test_json_match_is_strict():
    fmt = JSONMatch(["item"], allowed={"item": ["flour", "salt"]})
    assert fmt.score(EX, '{"item": "flour"}').passed
    assert not fmt.score(EX, ' {"item": "flour"}').passed
    assert not fmt.score(EX, '{"item": "meh"}').passed
    assert not fmt.score(EX, '{"item": "flour", "x": 1}').passed
    assert not fmt.score(EX, '{"item": ["unhashable"]}').passed


def test_one_of_and_contains():
    assert OneOf({"a", "b"}).score(EX, "a").passed
    assert not OneOf({"a"}).score(EX, ["unhashable"]).passed
    assert Contains().score(EX, "It is FLOUR.").passed
    assert not Contains("zzz").score(EX, "abc").passed


def test_function_scorer_coerces_return_types():
    @scorer
    def length_ok(example, output):
        return len(output) < 5, "too long" if len(output) >= 5 else ""

    @scorer(name="half")
    def h(example, output):
        return 0.5

    assert length_ok.name == "length_ok" and isinstance(length_ok, Scorer)
    assert length_ok.score(EX, "abc").passed
    assert length_ok.score(EX, "abcdef").reason == "too long"
    assert h.score(EX, "x").value == 0.5 and h.name == "half"


def test_async_function_scorer():
    @scorer
    async def judge(example, output):
        await asyncio.sleep(0)
        return Score("judge", 1.0, reason="looks right")

    assert asyncio.run(judge.score(EX, "x")).reason == "looks right"
    assert judge.blocking is False


def test_all_of_and_any_of_compose_children():
    from evalkit import AllOf, AnyOf

    @scorer(name="short")
    async def short(example, output):
        return (len(output) <= 8, f"length {len(output)}")

    both = AllOf([ExactMatch(), short])
    ok = asyncio.run(both.score(EX, "flour"))
    assert ok.passed and ok.value == 1.0 and ok.metadata["children"]["short"]["passed"]
    bad = asyncio.run(both.score(EX, "flour!!!!!"))
    assert not bad.passed and bad.value == 0.0
    assert "exact_match: expected 'flour'" in bad.reason and "short: length 10" in bad.reason

    either = AnyOf([ExactMatch(), Contains("flou")], name="lenient")
    s = asyncio.run(either.score(EX, "some flour, say"))
    assert s.passed and s.name == "lenient" and s.value == 1.0
    assert isinstance(both, Scorer)
    with pytest.raises(ValueError, match="at least two"):
        AllOf([ExactMatch()])


def test_dataset_stats():
    from evalkit import dataset_from_records
    ds = dataset_from_records([
        {"input": "a", "expected": "x", "tags": ["short"], "unit": "g"},
        {"input": "b", "expected": "y", "tags": ["short", "odd"]},
        {"input": {"q": 1}},
    ], name="mini")
    st = ds.stats()
    assert (st.n, st.n_with_expected, st.n_untagged) == (3, 2, 1)
    assert st.tags == {"short": 2, "odd": 1}
    assert st.metadata_keys == {"unit": 1} and st.input_types == {"str": 2, "dict": 1}
    assert "Dataset 'mini': 3 cases" in str(st) and "tags: short (2), odd (1); untagged: 1" in str(st)
