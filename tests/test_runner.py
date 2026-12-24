import asyncio
import json
import threading
import time

import pytest

from evalkit import (Dataset, dataset_from_records, ExactMatch, Example, RegexMatch, Runner, Score, TaskError, scorer)


def make_ds(n=20):
    return dataset_from_records(
        [{"id": f"e{i}", "input": i, "expected": str(i * 2), "group": i % 2} for i in range(n)],
        name="doubles")


def double(x):
    return str(x * 2)


def test_multiple_scorers_and_summary():
    @scorer(blocking=False)
    def is_even(example, output):
        return int(output) % 4 == 0

    res = Runner(double, [ExactMatch(), RegexMatch(r"\d+"), is_even]).run(make_ds())
    s = res.summary()
    assert s["exact_match"].pass_rate == 1.0
    assert s["regex_match"].pass_rate == 1.0
    assert s["is_even"].n_passed == 10
    assert [r.example.id for r in res] == [f"e{i}" for i in range(20)]  # dataset order kept
    # 2 of 3 scorers pass on the odd cases: average 0.67 >= 0.5, so the case still passes.
    assert len(res.failures()) == 0 and len(res.failures("is_even")) == 10
    strict = Runner(double, [ExactMatch(), RegexMatch(r"\d+"), is_even], required=["is_even"]).run(make_ds())
    assert len(strict.failures()) == 10
    assert set(res.by("group")) == {0, 1}
    assert "exact_match" in res.format_summary()


def test_task_errors_are_isolated_and_count_as_zero():
    def flaky(x):
        if x == 3:
            raise ValueError("boom")
        return str(x * 2)

    res = Runner(flaky, ExactMatch()).run(make_ds(5))
    assert len(res.errors) == 1 and "ValueError: boom" in res.errors[0].error
    assert res.summary()["exact_match"].pass_rate == pytest.approx(0.8)
    assert res.summary()["exact_match"].n_scorer_errors == 0
    with pytest.raises(TaskError, match="1 of 5"):
        res.raise_on_errors()


def test_scorer_crash_is_recorded_not_raised():
    @scorer
    def broken(example, output):
        raise RuntimeError("nope")

    res = Runner(double, [ExactMatch(), broken]).run(make_ds(3))
    assert res.summary()["exact_match"].pass_rate == 1.0
    assert res.summary()["broken"].n_scorer_errors == 3
    assert "RuntimeError: nope" in res.results[0].scores["broken"].error


def test_bad_scorer_return_is_an_error():
    class Bad:
        name = "bad"
        def score(self, example, output):
            return True  # not a Score

    res = Runner(double, Bad()).run(make_ds(1))
    assert "not Score" in res.results[0].scores["bad"].error


def test_concurrency_is_bounded_for_sync_tasks():
    live, peak, lock = 0, 0, threading.Lock()

    def slow(x):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.02)
        with lock:
            live -= 1
        return str(x * 2)

    t0 = time.perf_counter()
    Runner(slow, ExactMatch(), concurrency=4).run(make_ds(20))
    assert peak == 4
    assert time.perf_counter() - t0 < 20 * 0.02  # actually ran in parallel


def test_async_task_and_async_scorer():
    async def task(x):
        await asyncio.sleep(0.01)
        return str(x * 2)

    @scorer
    async def judge(example, output):
        await asyncio.sleep(0)
        return Score("judge", 1.0)

    res = Runner(task, [ExactMatch(), judge], concurrency=50).run(make_ds(100))
    assert res.summary()["judge"].pass_rate == 1.0
    assert res.duration_s < 1.0


def test_retries_with_backoff_then_success():
    calls = {}

    def flaky(x):
        calls[x] = calls.get(x, 0) + 1
        if calls[x] < 3:
            raise ConnectionError("rate limited")
        return str(x * 2)

    res = Runner(flaky, ExactMatch(), retries=2, backoff_s=0.001).run(make_ds(3))
    assert not res.errors and all(r.attempts == 3 for r in res)

    res = Runner(flaky, ExactMatch(), retries=5, retry_on=(TimeoutError,), backoff_s=0.001).run(
        Dataset([Example(id="z", input=99, expected="198")]))
    assert res.results[0].attempts == 1 and res.errors  # ConnectionError not retryable here


def test_timeout():
    async def hang(x):
        await asyncio.sleep(5)

    res = Runner(hang, ExactMatch(), timeout_s=0.05).run(make_ds(2))
    assert all("TimeoutError" in r.error for r in res)


def test_pass_example_and_on_result_callback():
    seen = []
    res = Runner(lambda ex: ex.expected, ExactMatch(), pass_example=True,
                 on_result=seen.append).run(make_ds(5))
    assert res.summary()["exact_match"].pass_rate == 1.0
    assert len(seen) == 5


def test_validation_of_config():
    with pytest.raises(ValueError, match="unique"):
        Runner(double, [ExactMatch(), ExactMatch()])
    with pytest.raises(TypeError, match="not a Scorer"):
        Runner(double, [lambda e, o: True])
    with pytest.raises(ValueError):
        Runner(double, [])


def test_run_inside_event_loop_points_to_arun():
    async def main():
        r = Runner(double, ExactMatch())
        with pytest.raises(RuntimeError, match="arun"):
            r.run(make_ds(1))
        return await r.arun(make_ds(2))
    assert len(asyncio.run(main())) == 2


def test_save_writes_run_and_results(tmp_path):
    res = Runner(double, ExactMatch()).run(make_ds(4))
    out = res.save(tmp_path)
    meta = json.loads((out / "run.json").read_text())
    assert meta["dataset"]["fingerprint"] == make_ds(4).fingerprint
    assert meta["summary"]["exact_match"]["pass_rate"] == 1.0
    lines = (out / "results.jsonl").read_text().splitlines()
    assert len(lines) == 4 and json.loads(lines[0])["scores"]["exact_match"]["passed"]


def test_a_long_run_adds_little_time_of_its_own():
    ds = dataset_from_records({"input": i, "expected": str(i * 2)} for i in range(12_000))

    async def task(x):
        return str(x * 2)

    t0 = time.perf_counter()
    res = Runner(task, [ExactMatch(), RegexMatch(r"\d+")], concurrency=64).run(ds)
    assert res.summary()["exact_match"].n_passed == 12_000
    assert time.perf_counter() - t0 < 10
