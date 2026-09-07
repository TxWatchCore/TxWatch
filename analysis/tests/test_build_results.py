"""Aggregation from recorded runs to manuscript tables.

The runs here are synthesised in the harness's own output format, so nothing in
this suite needs the IEEE-CIS dataset, the trained model or a real benchmark
run. Every expected number is hand-computed and worked out in the docstring or a
comment, so a failure says which aggregate is wrong rather than that two
implementations disagree.

What is being pinned is the part that could silently corrupt a published table:
that warmup and error rows are excluded and counted, that percentiles are taken
over the pooled measured set, that per-rep figures stay inside their rep, that
fidelity joins on tx_id against ground truth from the run itself, and that a run
which predates output-space alignment produces no fidelity number at all.
"""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import analyze_benchmark
import build_results as br

N_FEATURES = 4

# One transaction's exact TreeSHAP vector, used as ground truth throughout.
# mean|exact| = (1 + 2 + 0.5 + 0)/4 = 0.875.
EXACT = [1.0, -2.0, 0.5, 0.0]
# Differs from EXACT by 0 + 2 + 1 + 0 = 3 over 4 features, so MAE = 0.75 and
# relative MAE = 0.75 / 0.875 = 0.857142...
APPROX = [1.0, 0.0, 1.5, 0.0]


# ── Synthesised runs ──────────────────────────────────────────────────────────

def _row(**overrides) -> dict:
    row = {field.name: None for field in br.SYNTH_SCHEMA}
    row.update({
        "run_id": "testrun", "rep": 0, "strategy": "exact_tree", "order_index": 0,
        "block_index": 0, "within_block_index": 0, "warmup": False, "tx_id": 1,
        "tx_row": 0, "wall_start_ns": 1, "infer_start_ns": 1, "infer_end_ns": 2,
        "shap_start_ns": 2, "shap_end_ns": 12, "infer_ns": 1, "shap_ns": 10_000_000,
        "strategy_reported_ms": 10.0, "score": 0.5, "shap_values": list(EXACT),
        "error": None,
    })
    row.update(overrides)
    return row


def _write_run(run_dir, rows, *, run_id="testrun", output_space="raw_margin_log_odds",
               model_sha="a" * 64, status="complete", run_kind="strategy_latency",
               block_overrides=None) -> dict:
    """Write a run directory the way benchmark.py writes one.

    The manifest is derived from the rows so the fixture passes
    analyze_benchmark.check() by default; the keyword arguments exist to break
    that on purpose — an absent output space is the interesting case.
    """
    import hashlib

    run_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        row.setdefault("run_id", run_id)
        row["run_id"] = run_id
    batch = {field.name: [row.get(field.name) for row in rows]
             for field in br.SYNTH_SCHEMA}
    records_path = run_dir / "records.parquet"
    pq.write_table(pa.table(batch, schema=br.SYNTH_SCHEMA), records_path)

    counts, order = {}, {}
    for row in rows:
        entry = counts.setdefault((row["rep"], row["strategy"]), {"warmup": 0, "timed": 0})
        entry["warmup" if row["warmup"] else "timed"] += 1
        rep_order = order.setdefault(str(row["rep"]), [])
        if row["strategy"] not in rep_order:
            rep_order.append(row["strategy"])

    strategies = sorted({row["strategy"] for row in rows})
    blocks = []
    for i, ((rep, name), count) in enumerate(counts.items()):
        block = {
            "block_index": i, "rep": rep, "strategy": name,
            "position_in_rep": order[str(rep)].index(name),
            "warmup": count["warmup"], "timed": count["timed"],
            "wall_start": "2026-01-01T00:00:00.000+00:00", "duration_ns": 1_000_000,
            "load_average_at_start": [0.5, 0.4, 0.3],
            "thermal_at_end": {"captured": True, "throttled": False},
        }
        block.update((block_overrides or {}).get((rep, name), {}))
        blocks.append(block)

    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "run_kind": run_kind,
        "status": status,
        "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:00:10+00:00",
        "config": {
            "strategies": strategies,
            "output_space": output_space,
            "reps": len(order),
            "warmup_per_block": max(c["warmup"] for c in counts.values()),
            "transactions_per_block": {name: c["timed"] for (_, name), c in counts.items()},
            "shuffle_strategy_order": True,
            "order_seed": 7,
            "n_features": N_FEATURES,
            "execution_order": order,
        },
        "measurement_conditions": {"checks": {}, "all_passed": True, "failed": [],
                                   "waived": False},
        # output_space=None reproduces a run recorded before the strategies
        # declared the space they attribute — the case fidelity must refuse.
        "strategies": {name: ({"class": "Synthetic", "params": {}}
                              if output_space is None else
                              {"class": "Synthetic", "params": {},
                               "output_space": output_space})
                       for name in strategies},
        "blocks": blocks,
        "dataset": {"encoded_matrix": {"shape": [4, N_FEATURES], "sha256": "0" * 64}},
        "artifacts": {"txwatch_v3_lgbm.pkl": {"path": "ml/models/txwatch_v3_lgbm.pkl",
                                              "present": True, "sha256": model_sha}},
        "environment": {"git": {"commit": "b" * 40, "commit_short": "bbbbbbb",
                                "dirty": False},
                        "libraries": {"shap": "0.52.0"},
                        "hardware": {"machine": "arm64", "cpu_brand": "test"}},
        "records": {"path": records_path.name, "format": "parquet",
                    "columns": [f.name for f in br.SYNTH_SCHEMA], "rows": len(rows),
                    "sha256": hashlib.sha256(records_path.read_bytes()).hexdigest()},
        "counts": {"records_written": len(rows), "errors": 0, "blocks": len(blocks)},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _load(run_dir) -> dict:
    """A run in the shape build_results passes around internally."""
    manifest, table = analyze_benchmark.load_run(run_dir)
    return {"run_dir": run_dir, "run_id": manifest["run_id"], "manifest": manifest,
            "table": table}


def _latency_rows(strategy, ms_values, *, rep=0, warmup_ms=(), start=0):
    """One block: `warmup_ms` flagged rows, then one timed row per value in `ms_values`."""
    rows = []
    for i, ms in enumerate(list(warmup_ms) + list(ms_values)):
        is_warmup = i < len(warmup_ms)
        rows.append(_row(rep=rep, strategy=strategy, order_index=start + i,
                         within_block_index=i, warmup=is_warmup,
                         tx_id=1 + (i - len(warmup_ms)) % max(len(ms_values), 1),
                         shap_ns=int(ms * 1e6)))
    return rows


# ── Warmup and error exclusion ────────────────────────────────────────────────

def test_warmup_records_are_dropped_and_counted(tmp_path):
    """The harness flags warmup instead of dropping it, so the exclusion has to
    happen here — and be reported, or nobody can check it happened.

    Ten timed rows at 1..10 ms with three 1000 ms warmup rows in front. Included,
    the warmup would drag the median from 5.5 ms to 8 ms.
    """
    rows = _latency_rows("exact_tree", range(1, 11), warmup_ms=(1000.0, 1000.0, 1000.0))
    _write_run(tmp_path / "run", rows)
    measured, counts = br.partition_records(_load(tmp_path / "run")["table"], "testrun")

    assert counts["exact_tree"] == {"records": 13, "warmup": 3, "errors": 0,
                                    "missing_timing": 0, "no_shap_values": 0,
                                    "measured": 10}
    assert len(measured) == 10
    assert max(row["shap_ns"] for row in measured) == 10_000_000


def test_error_records_are_dropped_and_counted(tmp_path):
    """A failed row's shap_ns timed a failure, not an explanation."""
    rows = _latency_rows("exact_tree", [1.0, 2.0])
    rows.append(_row(strategy="exact_tree", order_index=9, warmup=False, tx_id=3,
                     shap_ns=999_000_000, shap_values=None, error="ValueError: boom"))
    _write_run(tmp_path / "run", rows)
    _, counts = br.partition_records(_load(tmp_path / "run")["table"], "testrun")

    assert counts["exact_tree"]["errors"] == 1
    assert counts["exact_tree"]["measured"] == 2


def test_a_warmup_row_that_also_errored_is_counted_once_as_warmup(tmp_path):
    """It was never going to be measured; counting it as an error would overstate
    how often the strategy failed."""
    rows = _latency_rows("exact_tree", [1.0])
    rows.append(_row(strategy="exact_tree", order_index=5, warmup=True, tx_id=1,
                     shap_values=None, error="ValueError: boom"))
    _write_run(tmp_path / "run", rows)
    _, counts = br.partition_records(_load(tmp_path / "run")["table"], "testrun")

    assert (counts["exact_tree"]["warmup"], counts["exact_tree"]["errors"]) == (1, 0)


def test_a_measured_row_without_a_vector_still_counts_for_latency(tmp_path):
    """Its timing was a real timing; only its fidelity is missing."""
    rows = _latency_rows("exact_tree", [1.0, 2.0])
    rows[-1]["shap_values"] = None
    _write_run(tmp_path / "run", rows)
    _, counts = br.partition_records(_load(tmp_path / "run")["table"], "testrun")

    assert counts["exact_tree"]["no_shap_values"] == 1
    assert counts["exact_tree"]["measured"] == 2


def test_records_missing_a_column_are_refused_not_guessed():
    """A file without shap_ns is not a strategy-latency run, and half-aggregating
    it would produce a table with no way to say what was missing."""
    table = pa.table({"strategy": ["exact_tree"], "warmup": [False]})
    with pytest.raises(SystemExit, match="missing columns"):
        br.partition_records(table, "testrun")


def test_totals_add_up_across_runs_and_strategies():
    per_run = {
        "run-a": {"exact_tree": {"records": 13, "warmup": 3, "errors": 0,
                                 "missing_timing": 0, "no_shap_values": 0, "measured": 10}},
        "run-b": {"kernel_200": {"records": 5, "warmup": 1, "errors": 1,
                                 "missing_timing": 0, "no_shap_values": 0, "measured": 3}},
    }
    assert br.total_counts(per_run) == {"records": 18, "warmup": 4, "errors": 1,
                                        "missing_timing": 0, "no_shap_values": 0,
                                        "measured": 13}


# ── Latency ───────────────────────────────────────────────────────────────────

def test_percentiles_are_taken_over_the_measured_records(tmp_path):
    """1..10 ms: p50 = 5.5, and p95 = 9.55 by numpy's linear interpolation
    (index 0.95 x 9 = 8.55, so 9 + 0.55 x (10 - 9))."""
    _write_run(tmp_path / "run", _latency_rows("exact_tree", range(1, 11),
                                               warmup_ms=(500.0,)))
    measured, _ = br.partition_records(_load(tmp_path / "run")["table"], "testrun")
    table = br.latency_table(measured, resamples=50, seed=1, level=0.95)

    assert table["exact_tree"]["n"] == 10
    assert table["exact_tree"]["p50_ms"]["value"] == pytest.approx(5.5)
    assert table["exact_tree"]["p95_ms"]["value"] == pytest.approx(9.55)
    assert table["exact_tree"]["min_ms"] == pytest.approx(1.0)
    assert table["exact_tree"]["max_ms"] == pytest.approx(10.0)


def test_measurements_are_pooled_across_reps(tmp_path):
    """Two reps of 1..5 ms and 6..10 ms pool to 1..10, so p50 is 5.5 — not the
    mean of the two per-rep medians (3 and 8, which also averages to 5.5 here
    only by coincidence) and not either rep on its own."""
    rows = (_latency_rows("exact_tree", [1.0, 2.0, 3.0, 4.0, 5.0], rep=0)
            + _latency_rows("exact_tree", [6.0, 7.0, 8.0, 9.0, 10.0], rep=1, start=100))
    _write_run(tmp_path / "run", rows)
    measured, _ = br.partition_records(_load(tmp_path / "run")["table"], "testrun")
    table = br.latency_table(measured, resamples=50, seed=1, level=0.95)

    assert table["exact_tree"]["n"] == 10
    assert table["exact_tree"]["p50_ms"]["value"] == pytest.approx(5.5)


def test_the_interval_is_a_seeded_bootstrap_that_brackets_the_estimate(tmp_path):
    """Two people analysing the same run must get the same interval, and it must
    lie inside the observed range — a bootstrap cannot invent values."""
    _write_run(tmp_path / "run", _latency_rows("exact_tree", range(1, 21)))
    measured, _ = br.partition_records(_load(tmp_path / "run")["table"], "testrun")

    first = br.latency_table(measured, resamples=200, seed=7, level=0.95)
    second = br.latency_table(measured, resamples=200, seed=7, level=0.95)
    entry = first["exact_tree"]["p50_ms"]
    assert entry == second["exact_tree"]["p50_ms"]
    assert 1.0 <= entry["ci_low"] <= entry["value"] <= entry["ci_high"] <= 20.0
    assert (entry["resamples"], entry["seed"]) == (200, 7)


def test_speedup_is_measured_against_exact_treeshap(tmp_path):
    """exact p50 = 10 ms, reduced p50 = 2 ms, so 5x — the claim the write-up
    makes, computed here rather than left as arithmetic for the reader."""
    rows = (_latency_rows("exact_tree", [10.0, 10.0])
            + _latency_rows("reduced_tree_50", [2.0, 2.0], start=50))
    _write_run(tmp_path / "run", rows)
    measured, _ = br.partition_records(_load(tmp_path / "run")["table"], "testrun")
    table = br.latency_table(measured, resamples=50, seed=1, level=0.95)

    assert table["reduced_tree_50"]["speedup_vs_exact_p50"] == pytest.approx(5.0)
    assert table["exact_tree"]["speedup_vs_exact_p50"] == pytest.approx(1.0)
    assert br.strategy_order(table) == ["reduced_tree_50", "exact_tree"]


# ── Per-rep stability ─────────────────────────────────────────────────────────

def test_per_rep_figures_stay_inside_their_rep(tmp_path):
    """The whole point of the table: one rep at 1..5 ms and one at 100..104 ms
    must show as 3 ms and 102 ms, not as one pooled number that hides the
    difference."""
    rows = (_latency_rows("exact_tree", [1.0, 2.0, 3.0, 4.0, 5.0], rep=0)
            + _latency_rows("exact_tree", [100.0, 101.0, 102.0, 103.0, 104.0], rep=1,
                            start=100))
    _write_run(tmp_path / "run", rows)
    run = _load(tmp_path / "run")
    measured, _ = br.partition_records(run["table"], "testrun")
    stability = br.stability_table(measured, [run])

    by_rep = {row["rep"]: row for row in stability}
    assert by_rep[0]["p50_ms"] == pytest.approx(3.0)
    assert by_rep[1]["p50_ms"] == pytest.approx(102.0)
    assert by_rep[0]["n"] == by_rep[1]["n"] == 5


def test_each_rep_carries_its_blocks_timestamp_load_and_thermal_state(tmp_path):
    """A reader asking "was this rep thermally favoured?" needs the answer on the
    same row as the number, not in a separate file."""
    rows = (_latency_rows("exact_tree", [1.0], rep=0)
            + _latency_rows("exact_tree", [2.0], rep=1, start=10))
    _write_run(tmp_path / "run", rows, block_overrides={
        (1, "exact_tree"): {"load_average_at_start": [7.5, 6.0, 5.0],
                            "wall_start": "2026-01-01T00:05:00.000+00:00",
                            "thermal_at_end": {"captured": True, "throttled": True}},
    })
    run = _load(tmp_path / "run")
    measured, _ = br.partition_records(run["table"], "testrun")
    hot = next(row for row in br.stability_table(measured, [run]) if row["rep"] == 1)

    assert hot["load_average_1m"] == 7.5
    assert hot["wall_start"] == "2026-01-01T00:05:00.000+00:00"
    assert hot["throttled"] is True
    assert hot["position_in_rep"] == 0


def test_spread_reports_the_ratio_between_the_slowest_and_fastest_rep():
    """Reps at 10 and 12 ms: max/min = 1.2. That ratio is the answer to whether
    pooling the reps was fair."""
    rows = [{"strategy": "exact_tree", "run_id": "r", "rep": 0, "p50_ms": 10.0},
            {"strategy": "exact_tree", "run_id": "r", "rep": 1, "p50_ms": 12.0}]
    spread = br.stability_spread(rows)["exact_tree"]

    assert (spread["reps"], spread["p50_min_ms"], spread["p50_max_ms"]) == (2, 10.0, 12.0)
    assert spread["p50_max_over_min"] == pytest.approx(1.2)


# ── Intervals ─────────────────────────────────────────────────────────────────

def test_mean_ci_reports_the_mean_and_brackets_it():
    """1..10 has mean 5.5, and a bootstrap of the mean cannot escape [1, 10]."""
    entry = br.mean_ci(list(range(1, 11)), resamples=500, seed=3, level=0.95)
    assert entry["value"] == pytest.approx(5.5)
    assert 1.0 < entry["ci_low"] <= 5.5 <= entry["ci_high"] < 10.0
    assert entry["statistic"] == "mean"


def test_mean_ci_is_seeded():
    assert br.mean_ci([1.0, 2.0, 9.0], 200, 5, 0.95) == br.mean_ci([1.0, 2.0, 9.0], 200,
                                                                   5, 0.95)


def test_mean_ci_matches_percentile_ci_on_the_shape_of_its_answer():
    """The two must be readable in one table, which means the same keys and the
    same treatment of the degenerate cases."""
    mean = br.mean_ci([1.0, 2.0], 100, 1, 0.95)
    percentile = analyze_benchmark.percentile_ci([1.0, 2.0], 50, 100, 1, 0.95)
    assert set(mean) - {"statistic"} == set(percentile) - {"percentile"}


def test_a_single_observation_gets_no_interval():
    """A zero-width interval would read as precision rather than as one sample."""
    entry = br.mean_ci([4.0], 1000, 1, 0.95)
    assert (entry["n"], entry["value"], entry["ci_low"]) == (1, 4.0, None)


def test_an_empty_sample_gets_no_number_at_all():
    assert br.mean_ci([], 1000, 1, 0.95) is None


def test_aggregate_metric_excludes_undefined_values_and_counts_them():
    """fidelity.py returns None where a metric does not exist (a constant
    magnitude vector has no rank correlation). Those must not be read as zeros,
    which would understate a strategy's agreement."""
    result = br.aggregate_metric([1.0, None, 3.0, None], resamples=100, seed=1,
                                 level=0.95)
    assert (result["n"], result["n_undefined"]) == (2, 2)
    assert result["mean"]["value"] == pytest.approx(2.0)
    assert result["median"]["value"] == pytest.approx(2.0)


# ── Fidelity: the output-space gate ───────────────────────────────────────────

def test_a_run_predating_output_space_alignment_gets_no_fidelity_numbers(tmp_path):
    """The correctness gate. Such a run mixed log-odds and probability
    attributions, so differencing them is arithmetic on incompatible units — the
    result is refused outright rather than emitted with a caveat.
    """
    rows = (_latency_rows("exact_tree", [10.0, 10.0])
            + _latency_rows("reduced_tree_50", [2.0, 2.0], start=50))
    for row in rows:
        if row["strategy"] == "reduced_tree_50":
            row["shap_values"] = list(APPROX)
    _write_run(tmp_path / "run", rows, output_space=None)

    records, refusals, meta = br.fidelity_records([_load(tmp_path / "run")], [],
                                                  tmp_path / "cache.parquet")
    assert records == []
    assert len(refusals) == 1
    assert "predates output-space alignment" in refusals[0]["reason"]
    # No cache was even opened, so no ground truth was read from the run.
    assert (meta["caches"], meta["output_space"], meta["model_sha256"]) == (0, None, None)


def test_the_refusal_is_visible_in_the_written_output(tmp_path):
    """A refusal that only appeared on stderr would leave fidelity.md looking
    merely empty."""
    rows = _latency_rows("exact_tree", [10.0, 10.0])
    _write_run(tmp_path / "run", rows, output_space=None)
    out = tmp_path / "results"
    br.build([_load(tmp_path / "run")], out, resamples=50, seed=1, level=0.95,
             cache_path=out / "cache.parquet")

    assert "predates output-space alignment" in (out / "fidelity.md").read_text()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["fidelity"]["table"] == {}
    assert summary["fidelity"]["refusals"][0]["run_id"] == "testrun"


def test_runs_against_different_models_are_not_pooled(tmp_path):
    """(model hash, output space) *is* the definition of ground truth here. Two
    models mean two ground truths, and one row per strategy has nowhere to say
    which one it was measured against."""
    for name, sha in (("a", "a" * 64), ("b", "b" * 64)):
        _write_run(tmp_path / name, _latency_rows("exact_tree", [10.0]),
                   run_id=f"run-{name}", model_sha=sha)
    runs = [_load(tmp_path / "a"), _load(tmp_path / "b")]
    measured = []
    for run in runs:
        rows, _ = br.partition_records(run["table"], run["run_id"])
        measured += rows

    records, refusals, _ = br.fidelity_records(runs, measured, tmp_path / "cache.parquet")
    assert records == []
    assert any("different ground truths" in refusal["reason"] for refusal in refusals)


# ── Fidelity: the metrics ─────────────────────────────────────────────────────

def _fidelity_run(tmp_path, *, approx_tx=(1, 2), exact_tx=(1, 2)):
    """A run where exact_tree explains `exact_tx` and one approximation explains
    `approx_tx`, so the tx_id join can be tested with and without a match."""
    rows = []
    for i, tx in enumerate(exact_tx):
        rows.append(_row(strategy="exact_tree", order_index=i, within_block_index=i,
                         tx_id=tx, shap_ns=10_000_000, shap_values=list(EXACT)))
    for i, tx in enumerate(approx_tx):
        rows.append(_row(strategy="reduced_tree_50", order_index=100 + i,
                         within_block_index=i, tx_id=tx, shap_ns=2_000_000,
                         shap_values=list(APPROX)))
    _write_run(tmp_path / "run", rows)
    run = _load(tmp_path / "run")
    measured, _ = br.partition_records(run["table"], run["run_id"])
    return run, measured


def test_metrics_are_joined_per_transaction_against_the_runs_own_ground_truth(tmp_path):
    """MAE = (0 + 2 + 1 + 0)/4 = 0.75 log-odds and relative MAE = 0.75/0.875 =
    0.857, for each of the two transactions — so the mean and the median are
    both that, and the interval is degenerate rather than absent."""
    run, measured = _fidelity_run(tmp_path)
    records, refusals, meta = br.fidelity_records([run], measured,
                                                  tmp_path / "cache.parquet")
    assert refusals == []
    assert meta["output_space"] == "raw_margin_log_odds"
    assert meta["ground_truth_transactions"] == 2

    table = br.fidelity_table(records, resamples=100, seed=1, level=0.95)
    metrics = table["reduced_tree_50"]["metrics"]
    assert table["reduced_tree_50"]["transactions"] == 2
    assert metrics["mae"]["mean"]["value"] == pytest.approx(0.75)
    assert metrics["relative_mae"]["mean"]["value"] == pytest.approx(0.75 / 0.875)
    assert metrics["relative_mae"]["median"]["value"] == pytest.approx(0.75 / 0.875)


def test_comparisons_and_distinct_transactions_are_counted_separately(tmp_path):
    """Two reps explaining the same two transactions give four comparisons over
    two transactions. Quoting the four as "transactions" would double the
    apparent sample behind every interval."""
    rows = []
    for rep in range(2):
        for i, tx in enumerate((1, 2)):
            rows.append(_row(rep=rep, strategy="exact_tree", order_index=rep * 10 + i,
                             within_block_index=i, tx_id=tx, shap_values=list(EXACT)))
            rows.append(_row(rep=rep, strategy="reduced_tree_50",
                             order_index=rep * 10 + 5 + i, within_block_index=i,
                             tx_id=tx, shap_values=list(APPROX)))
    _write_run(tmp_path / "run", rows)
    run = _load(tmp_path / "run")
    measured, _ = br.partition_records(run["table"], run["run_id"])

    records, _, _ = br.fidelity_records([run], measured, tmp_path / "cache.parquet")
    entry = br.fidelity_table(records, 50, 1, 0.95)["reduced_tree_50"]
    assert (entry["comparisons"], entry["transactions"]) == (4, 2)


def test_exact_tree_is_a_control_row_and_must_be_perfect(tmp_path):
    """It is compared against itself, so anything but a perfect score means the
    tx_id join is wrong and no other row can be trusted."""
    run, measured = _fidelity_run(tmp_path)
    records, _, _ = br.fidelity_records([run], measured, tmp_path / "cache.parquet")
    metrics = br.fidelity_table(records, 50, 1, 0.95)["exact_tree"]["metrics"]

    assert metrics["mae"]["mean"]["value"] == 0.0
    assert metrics["relative_mae"]["mean"]["value"] == 0.0
    assert metrics["top5_overlap"]["mean"]["value"] == 1.0
    assert metrics["spearman_abs"]["mean"]["value"] == pytest.approx(1.0)
    assert metrics["sign_agreement"]["mean"]["value"] == 1.0


def test_a_transaction_with_no_ground_truth_is_counted_not_computed(tmp_path):
    """A strategy can reach a transaction exact_tree never explained. Filling the
    gap in would mean measuring something here, which this script must never do —
    so the row is dropped and the drop is reported."""
    run, measured = _fidelity_run(tmp_path, approx_tx=(1, 2, 3), exact_tx=(1, 2))
    records, _, meta = br.fidelity_records([run], measured, tmp_path / "cache.parquet")

    assert meta["unmatched_transactions"] == {"reduced_tree_50": 1}
    assert sum(1 for r in records if r["strategy"] == "reduced_tree_50") == 2


def test_ground_truth_comes_from_the_recorded_exact_rows_not_a_recomputation(tmp_path):
    """The cache is populated from the run's own exact_tree records, so the
    comparison is against a vector produced by the same process and conditions
    as the approximation. Warmup rows are eligible: only their timing is
    suspect, never their attributions."""
    rows = [_row(strategy="exact_tree", order_index=0, within_block_index=0, warmup=True,
                 tx_id=7, shap_values=list(EXACT)),
            _row(strategy="exact_tree", order_index=1, within_block_index=1, tx_id=7,
                 shap_values=list(EXACT)),
            _row(strategy="reduced_tree_50", order_index=2, within_block_index=0,
                 tx_id=7, shap_values=list(APPROX))]
    _write_run(tmp_path / "run", rows)
    run = _load(tmp_path / "run")
    measured, _ = br.partition_records(run["table"], run["run_id"])

    records, _, meta = br.fidelity_records([run], measured, tmp_path / "cache.parquet")
    assert meta["cache_entries_added_per_run"] == {"testrun": 1}
    assert [r["mae"] for r in records if r["strategy"] == "reduced_tree_50"] == \
        [pytest.approx(0.75)]


# ── Discovery ─────────────────────────────────────────────────────────────────

def test_discovery_selects_strategy_latency_runs(tmp_path):
    """Including runs recorded before `run_kind` existed: they carry no such key
    and they are strategy-latency runs, which is the default this script and
    analyze_benchmark.py share."""
    _write_run(tmp_path / "one", _latency_rows("exact_tree", [1.0]), run_id="one")
    _write_run(tmp_path / "two", _latency_rows("exact_tree", [1.0]), run_id="two",
               run_kind="async_lag")
    manifest = _write_run(tmp_path / "three", _latency_rows("exact_tree", [1.0]),
                          run_id="three")
    del manifest["run_kind"]
    (tmp_path / "three" / "manifest.json").write_text(json.dumps(manifest))

    found, skipped = br.discover_runs(tmp_path)
    assert [p.name for p in found] == ["one", "three"]
    assert skipped == []


def test_a_run_still_being_recorded_is_skipped_with_its_reason(tmp_path):
    """The harness writes its manifest before the first measurement, so a
    "running" directory is a benchmark happening right now with a Parquet file
    that has no footer yet. Discovery must not break because someone is
    recording in the next terminal."""
    _write_run(tmp_path / "done", _latency_rows("exact_tree", [1.0]), run_id="done")
    _write_run(tmp_path / "live", _latency_rows("exact_tree", [1.0]), run_id="live",
               status="running")

    found, skipped = br.discover_runs(tmp_path)
    assert [p.name for p in found] == ["done"]
    assert skipped == [("live", "status is 'running', not complete")]


def test_naming_an_unfinished_run_explicitly_still_fails(tmp_path):
    """Skipping it during discovery is a convenience; asking for it by name is a
    request for a run that cannot be aggregated."""
    _write_run(tmp_path / "live", _latency_rows("exact_tree", [1.0]), run_id="live",
               status="running")
    _, problems = br.load_runs([tmp_path / "live"])
    assert any("status" in problem for problem in problems)


def test_a_manifest_that_disagrees_with_its_records_stops_everything(tmp_path):
    """Delegated to analyze_benchmark.check, and it must reach the caller as a
    problem rather than be worked around."""
    manifest = _write_run(tmp_path / "run", _latency_rows("exact_tree", [1.0, 2.0]))
    manifest["records"]["rows"] = 99
    (tmp_path / "run" / "manifest.json").write_text(json.dumps(manifest))

    _, problems = br.load_runs([tmp_path / "run"])
    assert any("rows" in problem for problem in problems)


# ── Emitted files ─────────────────────────────────────────────────────────────

def _built(tmp_path):
    run, measured = _fidelity_run(tmp_path)
    out = tmp_path / "results"
    report = br.build([run], out, resamples=50, seed=99, level=0.95,
                      cache_path=out / "cache.parquet")
    return out, report


def test_every_table_and_figure_file_is_written(tmp_path):
    out, _ = _built(tmp_path)
    written = {path.name for path in out.iterdir()}
    assert {"latency.md", "stability.md", "fidelity.md", "inventory.md", "summary.json",
            "latency_vs_fidelity.csv", "latency_percentiles.csv", "stability_per_rep.csv",
            "fidelity_per_transaction.csv"} <= written


def test_summary_json_carries_every_number_and_its_provenance(tmp_path):
    """The machine-readable half: a downstream tool must never have to parse the
    Markdown, and a number must never be quotable without knowing which run,
    commit, output space and bootstrap produced it."""
    out, _ = _built(tmp_path)
    summary = json.loads((out / "summary.json").read_text())

    assert summary["source_run_ids"] == ["testrun"]
    assert summary["source_runs"][0]["commit"] == "b" * 40
    assert summary["source_runs"][0]["records_rows"] == 4
    assert summary["output_space"] == "raw_margin_log_odds"
    assert summary["bootstrap"] == {"resamples": 50, "seed": 99, "ci_level": 0.95,
                                    "method": "percentile bootstrap"}
    assert summary["analysis_commit"]["commit"]
    assert summary["inventory"]["totals"]["measured"] == 4
    assert summary["latency"]["reduced_tree_50"]["p50_ms"]["value"] == pytest.approx(2.0)
    assert summary["fidelity"]["table"]["reduced_tree_50"]["metrics"]["mae"]["mean"][
        "value"] == pytest.approx(0.75)


def test_the_markdown_tables_are_well_formed(tmp_path):
    """Every row must have the same number of cells as the header. A metric label
    containing a "|" silently splits its column, which is invisible until the
    table is rendered."""
    out, _ = _built(tmp_path)
    for name in ("latency.md", "stability.md", "fidelity.md", "inventory.md"):
        tables, current = [], []
        for line in (out / name).read_text().splitlines():
            if line.startswith("|"):
                current.append(line)
            elif current:
                tables.append(current)
                current = []
        if current:
            tables.append(current)

        assert tables, f"{name} has no table"
        for table in tables:
            widths = {len(line.split("|")) for line in table}
            assert len(widths) == 1, f"{name} has a ragged table: {widths}"


def test_units_are_stated_where_they_could_be_misread(tmp_path):
    """MAE in log-odds is the number most likely to be quoted as a percentage."""
    out, _ = _built(tmp_path)
    assert "log-odds" in (out / "fidelity.md").read_text()
    assert "milliseconds" in (out / "latency.md").read_text()


def test_the_figure_data_is_one_row_per_strategy(tmp_path):
    """Data, not images: the CSVs are the plot inputs, so they have to be
    consumable by a plotting tool unchanged."""
    import csv

    out, _ = _built(tmp_path)
    with open(out / "latency_vs_fidelity.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["strategy"] for row in rows} == {"exact_tree", "reduced_tree_50"}
    reduced = next(row for row in rows if row["strategy"] == "reduced_tree_50")
    assert float(reduced["p50_ms"]) == pytest.approx(2.0)
    assert float(reduced["relative_mae_mean"]) == pytest.approx(0.75 / 0.875)
    assert float(reduced["speedup_vs_exact_p50"]) == pytest.approx(5.0)


def test_the_inventory_states_what_was_dropped(tmp_path):
    rows = _latency_rows("exact_tree", [1.0, 2.0], warmup_ms=(9.0, 9.0, 9.0))
    _write_run(tmp_path / "run", rows)
    out = tmp_path / "results"
    br.build([_load(tmp_path / "run")], out, resamples=50, seed=1, level=0.95,
             cache_path=out / "cache.parquet")
    assert "dropped 3 warmup" in (out / "inventory.md").read_text()


# ── Command line ──────────────────────────────────────────────────────────────

def test_smoke_mode_synthesises_a_run_when_the_machine_has_none(tmp_path):
    """docs/benchmark_runs/ is gitignored, so CI and a fresh clone have no run to
    analyse. Smoke mode makes its own so the whole pipeline is still exercised on
    every push, and the fabricated numbers are labelled as such."""
    out = tmp_path / "results"
    assert br.main(["--smoke", "--runs-dir", str(tmp_path / "none"),
                    "--out", str(out)]) == 0

    manifest = json.loads((out / "smoke_run" / "manifest.json").read_text())
    assert "SYNTHETIC" in manifest["tag"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["bootstrap"]["resamples"] == br.SMOKE_RESAMPLES
    assert summary["fidelity"]["table"]["exact_tree"]["metrics"]["mae"]["mean"][
        "value"] == 0.0


def test_a_refused_run_fails_the_command_unless_the_waiver_is_given(tmp_path):
    """Latency-only results are a legitimate output but not the one the
    manuscript needs, so the default is a non-zero exit that CI will catch."""
    _write_run(tmp_path / "run", _latency_rows("exact_tree", [1.0, 2.0]),
               output_space=None)
    out = tmp_path / "results"
    assert br.main([str(tmp_path / "run"), "--out", str(out)]) == 1
    assert br.main([str(tmp_path / "run"), "--out", str(out),
                    "--allow-no-fidelity"]) == 0
    assert (out / "latency.md").exists()


def test_no_runs_at_all_is_a_failure_not_an_empty_table(tmp_path):
    assert br.main(["--runs-dir", str(tmp_path / "none"),
                    "--out", str(tmp_path / "results")]) == 1


def test_a_broken_records_file_fails_the_command(tmp_path):
    """Most often a run being written right now. Either way, aggregating half a
    file is worse than stopping."""
    _write_run(tmp_path / "run", _latency_rows("exact_tree", [1.0]))
    (tmp_path / "run" / "records.parquet").write_bytes(b"not a parquet file")
    assert br.main([str(tmp_path / "run"), "--out", str(tmp_path / "results")]) == 1


def test_the_defaults_are_the_ones_the_service_already_publishes():
    """Two people quoting the same run must get the same interval, so the seed
    and resample count are the harness analysis script's, not a second set."""
    args = br.parse_args([])
    assert args.resamples == analyze_benchmark.BOOTSTRAP_RESAMPLES == 10000
    assert args.seed == analyze_benchmark.BOOTSTRAP_SEED
    assert args.smoke is False and args.allow_no_fidelity is False


# ── The synthetic-run schema ──────────────────────────────────────────────────

def test_the_synthetic_schema_matches_the_harnesss_record_schema():
    """build_results.py restates the record columns instead of importing
    benchmark.py, which would drag onnxruntime, shap and pandas into an
    analysis-only environment. This is the check that keeps the copy honest.

    Skipped where the harness's own dependencies are not installed, which is the
    case this duplication exists to serve.
    """
    benchmark = pytest.importorskip("benchmark")

    real = {field.name: field.type for field in benchmark.RECORD_SCHEMA}
    synthetic = {field.name: field.type for field in br.SYNTH_SCHEMA}
    assert set(synthetic) <= set(real), (
        f"columns not in the harness schema: {sorted(set(synthetic) - set(real))}")
    for name, dtype in synthetic.items():
        assert dtype == real[name], f"{name}: {dtype} != harness {real[name]}"


def test_the_synthetic_run_lays_rows_out_the_way_the_harness_does(tmp_path):
    """Fixed warmup first, cycling through the available transactions, then the
    timed rows in order — benchmark.block_sequence()'s contract. A fixture that
    drifted from it would test the aggregation against a layout that never
    occurs.
    """
    benchmark = pytest.importorskip("benchmark")

    br.write_synthetic_run(tmp_path / "run", run_id="synth",
                           strategies=("exact_tree",), reps=1, warmup=3, timed=2,
                           n_features=4)
    table = pq.read_table(tmp_path / "run" / "records.parquet")
    rows = table.select(["tx_row", "warmup"]).to_pylist()
    assert [(row["tx_row"], row["warmup"]) for row in rows] == \
        benchmark.block_sequence(3, 2)


def test_the_synthetic_run_passes_the_harnesss_own_consistency_checks(tmp_path):
    """It is only a useful stand-in if it is indistinguishable, to the loader,
    from a recorded run."""
    br.write_synthetic_run(tmp_path / "run", run_id="synth")
    manifest, table = analyze_benchmark.load_run(tmp_path / "run")
    assert analyze_benchmark.check(manifest, table, tmp_path / "run") == []


def test_dropping_warmup_actually_changes_the_synthetic_numbers(tmp_path):
    """The fixture's warmup rows are deliberately slower, so a regression that
    stopped excluding them would move a table rather than pass unnoticed."""
    br.write_synthetic_run(tmp_path / "run", run_id="synth")
    run = _load(tmp_path / "run")
    measured, counts = br.partition_records(run["table"], "synth")

    all_ms = [v / 1e6 for v in run["table"].column("shap_ns").to_pylist()]
    kept_ms = [row["shap_ns"] / 1e6 for row in measured]
    assert counts["exact_tree"]["warmup"] > 0
    assert np.percentile(kept_ms, 50) < np.percentile(all_ms, 50)


# ── Fidelity is aggregated over transactions, not measurements ────────────────

def _fid_rows(strategy="reduced_tree_50", reps=5, run_id="run-a", values=(0.1, 0.3)):
    """One record per (rep, transaction), with the metric constant across reps.

    That is what a real run looks like: every strategy is deterministic, so the
    same transaction explained in five reps yields five identical vectors and so
    five identical metric values.
    """
    rows = []
    for rep in range(reps):
        for tx_id, value in enumerate(values, start=1):
            rows.append({"run_id": run_id, "strategy": strategy, "rep": rep,
                         "tx_id": tx_id, "relative_mae": value, "top5_overlap": 1.0,
                         "spearman_abs": 1.0, "sign_agreement": 1.0, "mae": value})
    return rows


def test_repeated_measurements_of_one_transaction_collapse_to_one_value():
    collapsed = br.collapse_to_transactions(_fid_rows(reps=5, values=(0.1, 0.3)))
    assert len(collapsed) == 2, "two transactions, however many reps explained them"
    assert sorted(row["relative_mae"] for row in collapsed) == [0.1, 0.3]
    assert {row["reps"] for row in collapsed} == {5}


def test_the_same_transaction_in_two_runs_stays_two_clusters():
    """Different runs may use different artifacts, so their ground truth is not
    assumed to be the same vector."""
    rows = _fid_rows(run_id="run-a", reps=1) + _fid_rows(run_id="run-b", reps=1)
    assert len(br.collapse_to_transactions(rows)) == 4


def test_a_nondeterministic_metric_is_averaged_within_the_transaction():
    rows = [{"run_id": "r", "strategy": "s", "rep": rep, "tx_id": 1,
             "relative_mae": value, "top5_overlap": 1.0, "spearman_abs": 1.0,
             "sign_agreement": 1.0, "mae": value}
            for rep, value in enumerate([0.10, 0.20, 0.30])]
    collapsed = br.collapse_to_transactions(rows)
    assert len(collapsed) == 1
    assert collapsed[0]["relative_mae"] == pytest.approx(0.20)


def test_an_undefined_metric_stays_undefined_rather_than_becoming_zero():
    rows = [{"run_id": "r", "strategy": "s", "rep": 0, "tx_id": 1,
             "relative_mae": None, "top5_overlap": 1.0, "spearman_abs": None,
             "sign_agreement": 1.0, "mae": 0.0}]
    collapsed = br.collapse_to_transactions(rows)
    assert collapsed[0]["relative_mae"] is None
    assert collapsed[0]["spearman_abs"] is None


def test_reps_do_not_narrow_the_fidelity_interval():
    """The statistical point of collapsing.

    Five reps of a deterministic strategy carry exactly as much information
    about its fidelity as one rep does. If the interval tightened with rep
    count, the bootstrap would be resampling identical copies and every quoted
    fidelity interval in the write-up would be too narrow by roughly sqrt(reps).
    """
    values = tuple(0.05 * i for i in range(1, 21))   # 20 transactions, real spread
    one = br.fidelity_table(_fid_rows(reps=1, values=values), 2000, 7, 0.95)
    five = br.fidelity_table(_fid_rows(reps=5, values=values), 2000, 7, 0.95)

    key = "reduced_tree_50"
    assert one[key]["transactions"] == five[key]["transactions"] == 20
    assert one[key]["comparisons"] == 20 and five[key]["comparisons"] == 100
    for kind in ("mean", "median"):
        a = one[key]["metrics"]["relative_mae"][kind]
        b = five[key]["metrics"]["relative_mae"][kind]
        assert a["value"] == pytest.approx(b["value"]), "the point estimate is unchanged"
        assert a["ci_low"] == pytest.approx(b["ci_low"], abs=1e-9)
        assert a["ci_high"] == pytest.approx(b["ci_high"], abs=1e-9)


def test_the_reported_n_is_the_transaction_count():
    """An interval labelled n=500 that carries 100 transactions' information
    misrepresents itself, so the tables report both counts."""
    table = br.fidelity_table(_fid_rows(reps=5, values=(0.1, 0.2, 0.3)), 500, 7, 0.95)
    entry = table["reduced_tree_50"]
    assert entry["transactions"] == 3 and entry["comparisons"] == 15
    assert entry["reps_per_transaction"] == [5]
    assert entry["metrics"]["relative_mae"]["mean"]["n"] == 3
