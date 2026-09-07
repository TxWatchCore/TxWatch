"""Deferred-explanation lag instrumentation.

async_posthoc answers "no SHAP on the hot path" but leaves "so when does the
explanation arrive?" unanswered. These tests cover the recorder that answers it
and the bootstrap intervals that keep the answer honest about its own
uncertainty. No server and no dataset required.
"""
import threading

import pytest

import analyze_benchmark
import benchmark
from async_lag import AsyncLagRecorder


@pytest.fixture
def recorder():
    return AsyncLagRecorder(capacity=100)


# ── Recording one deferred explanation ────────────────────────────────────────

def test_records_the_full_interval_and_its_two_parts(recorder):
    dispatch = recorder.dispatch("tx-1")
    recorder.started(dispatch)
    record = recorder.complete(dispatch)

    assert record["transaction_id"] == "tx-1"
    assert record["dispatch_ns"] <= record["task_start_ns"] <= record["completion_ns"]
    assert record["lag_ns"] == record["completion_ns"] - record["dispatch_ns"]
    assert record["dispatch_wait_ns"] == record["task_start_ns"] - record["dispatch_ns"]
    assert record["deferred_compute_ns"] == record["completion_ns"] - record["task_start_ns"]
    # The parts must account for the whole, or the split is decoration.
    assert record["dispatch_wait_ns"] + record["deferred_compute_ns"] == record["lag_ns"]


def test_timestamps_are_monotonic_nanoseconds(recorder):
    first = recorder.complete(recorder.dispatch("a"))
    second = recorder.complete(recorder.dispatch("b"))
    assert second["dispatch_ns"] > first["dispatch_ns"]
    assert all(isinstance(r[k], int) for r in (first, second)
               for k in ("dispatch_ns", "completion_ns", "lag_ns"))


def test_records_the_worker_so_the_execution_model_is_never_lost(recorder):
    """A lag figure means different things on the event loop and in a threadpool."""
    dispatch = recorder.dispatch("tx-1")
    recorder.started(dispatch)
    assert recorder.complete(dispatch)["worker"] == threading.current_thread().name


def test_completion_without_a_start_still_records_the_lag(recorder):
    """Defensive: the headline interval must survive a missing intermediate mark."""
    record = recorder.complete(recorder.dispatch("tx-1"))
    assert record["lag_ns"] > 0
    assert record["dispatch_wait_ns"] is None and record["deferred_compute_ns"] is None


def test_a_failed_computation_is_recorded_not_dropped(recorder):
    record = recorder.complete(recorder.dispatch("tx-1"), error="ValueError: boom")
    assert record["error"] == "ValueError: boom"
    assert recorder.counters()["failed"] == 1
    assert len(recorder.snapshot()["records"]) == 1


# ── Queue depth ───────────────────────────────────────────────────────────────

def test_queue_depth_counts_outstanding_explanations(recorder):
    first, second, third = (recorder.dispatch(f"tx-{i}") for i in range(3))
    assert [d.inflight_at_dispatch for d in (first, second, third)] == [1, 2, 3]

    recorder.complete(second)
    assert recorder.counters()["inflight"] == 2
    assert recorder.dispatch("tx-4").inflight_at_dispatch == 3


def test_depth_returns_to_zero_when_everything_completes(recorder):
    for i in range(5):
        recorder.complete(recorder.dispatch(f"tx-{i}"))
    counters = recorder.counters()
    assert counters["inflight"] == 0
    assert counters["dispatched"] == counters["completed"] == 5


def test_concurrent_dispatch_and_completion_stay_consistent(recorder):
    """Completions land on threadpool workers while the loop dispatches more."""
    def worker(index):
        recorder.complete(recorder.dispatch(f"tx-{index}"))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    counters = recorder.counters()
    assert counters["dispatched"] == counters["completed"] == 40
    assert counters["inflight"] == 0
    seqs = [r["seq"] for r in recorder.snapshot()["records"]]
    assert sorted(seqs) == list(range(1, 41)), "every dispatch must get a unique sequence"


# ── Readout ───────────────────────────────────────────────────────────────────

def test_draining_clears_the_buffer_but_not_the_totals(recorder):
    for i in range(3):
        recorder.complete(recorder.dispatch(f"tx-{i}"))

    drained = recorder.snapshot(drain=True)
    assert len(drained["records"]) == 3
    assert drained["counters"]["buffered"] == 0
    assert recorder.snapshot()["records"] == []
    assert recorder.counters()["completed"] == 3, "totals are lifetime, not per readout"


def test_reading_without_draining_leaves_the_records(recorder):
    recorder.complete(recorder.dispatch("tx-1"))
    assert len(recorder.snapshot()["records"]) == 1
    assert len(recorder.snapshot()["records"]) == 1


def test_overflowing_the_buffer_is_counted_not_silent():
    """A measurement that vanishes quietly is worse than one that is missing loudly."""
    recorder = AsyncLagRecorder(capacity=3)
    for i in range(5):
        recorder.complete(recorder.dispatch(f"tx-{i}"))

    counters = recorder.counters()
    assert counters["buffered"] == 3 and counters["dropped"] == 2
    assert [r["transaction_id"] for r in recorder.snapshot()["records"]] == \
        ["tx-2", "tx-3", "tx-4"], "the oldest go first"


# ── Record schema ─────────────────────────────────────────────────────────────

def test_the_run_schema_carries_the_lag_columns():
    columns = {field.name for field in benchmark.RECORD_SCHEMA}
    assert {"dispatch_ns", "task_start_ns", "completion_ns", "lag_ns",
            "dispatch_wait_ns", "deferred_compute_ns", "inflight_at_dispatch",
            "worker", "client_rtt_ns"} <= columns


def test_lag_columns_are_nullable_for_synchronous_strategies():
    for name in ("lag_ns", "dispatch_wait_ns", "inflight_at_dispatch", "worker"):
        assert benchmark.RECORD_SCHEMA.field(name).nullable


# ── Percentiles with intervals ────────────────────────────────────────────────

def test_percentile_carries_an_interval_around_it():
    values = list(range(1, 201))
    result = analyze_benchmark.percentile_ci(values, 95)
    assert result["n"] == 200
    assert result["ci_low"] <= result["value"] <= result["ci_high"]
    assert result["ci_low"] < result["ci_high"], "200 samples cannot pin a p95 exactly"


def test_intervals_are_reproducible_and_report_their_seed():
    values = [float(i % 37) for i in range(300)]
    first = analyze_benchmark.percentile_ci(values, 99)
    second = analyze_benchmark.percentile_ci(values, 99)
    assert first == second
    assert first["seed"] == analyze_benchmark.BOOTSTRAP_SEED
    assert first["resamples"] == analyze_benchmark.BOOTSTRAP_RESAMPLES
    assert analyze_benchmark.percentile_ci(values, 99, seed=1) != first


def test_a_wider_sample_gives_a_wider_interval():
    tight = analyze_benchmark.percentile_ci([10.0] * 50 + [10.1] * 50, 50)
    loose = analyze_benchmark.percentile_ci(list(range(100)), 50)
    assert (loose["ci_high"] - loose["ci_low"]) > (tight["ci_high"] - tight["ci_low"])


def test_a_single_observation_reports_no_interval_rather_than_a_fake_one():
    result = analyze_benchmark.percentile_ci([42.0], 95)
    assert result["value"] == 42.0
    assert result["ci_low"] is None and result["ci_high"] is None


def test_no_samples_reports_nothing_rather_than_zero():
    assert analyze_benchmark.percentile_ci([], 50) is None
    assert analyze_benchmark.percentile_ci([None, None], 50) is None


# ── The distribution report ───────────────────────────────────────────────────

def _lag_row(**overrides):
    row = {field.name: None for field in benchmark.RECORD_SCHEMA}
    row.update({
        "run_id": "testrun", "rep": 0, "strategy": "async_posthoc", "order_index": 0,
        "block_index": 0, "within_block_index": 0, "warmup": False, "tx_id": 1,
        "tx_row": 0, "wall_start_ns": 1, "error": None,
        "dispatch_ns": 1_000_000, "task_start_ns": 1_500_000, "completion_ns": 9_000_000,
        "lag_ns": 8_000_000, "dispatch_wait_ns": 500_000, "deferred_compute_ns": 7_500_000,
        "inflight_at_dispatch": 1, "worker": "MainThread", "client_rtt_ns": 2_000_000,
    })
    row.update(overrides)
    return row


def _lag_table(rows):
    import pyarrow as pa

    batch = {field.name: [row.get(field.name) for row in rows]
             for field in benchmark.RECORD_SCHEMA}
    return pa.table(batch, schema=benchmark.RECORD_SCHEMA)


def test_lag_distribution_reports_milliseconds_and_the_split():
    table = _lag_table([_lag_row(order_index=i, lag_ns=(7 + i) * 1_000_000,
                                 dispatch_wait_ns=500_000,
                                 deferred_compute_ns=(7 + i) * 1_000_000 - 500_000)
                        for i in range(20)])
    summary = analyze_benchmark.lag_distribution(table)
    assert summary["lag"]["n"] == 20
    assert summary["lag"][50]["value"] == pytest.approx(16.5, abs=0.6)
    assert summary["dispatch_wait"][50]["value"] == pytest.approx(0.5)
    assert summary["workers"] == ["MainThread"]
    assert summary["inflight_at_dispatch"]["max"] == 1


def test_lag_distribution_excludes_warmup_and_failed_records():
    table = _lag_table([
        _lag_row(order_index=0, warmup=True, lag_ns=900_000_000),
        _lag_row(order_index=1, error="boom", lag_ns=900_000_000),
        _lag_row(order_index=2, lag_ns=8_000_000),
    ])
    summary = analyze_benchmark.lag_distribution(table)
    assert summary["lag"]["n"] == 1
    assert summary["lag"][50]["value"] == pytest.approx(8.0)


def test_lag_distribution_is_empty_for_a_synchronous_run():
    """Every other strategy answers in the response, so there is no lag to report."""
    table = _lag_table([_lag_row(strategy="exact_tree", lag_ns=None, dispatch_wait_ns=None,
                                 deferred_compute_ns=None, inflight_at_dispatch=None,
                                 worker=None)])
    summary = analyze_benchmark.lag_distribution(table)
    assert summary["lag"]["n"] == 0
    assert summary["lag"][95] is None
