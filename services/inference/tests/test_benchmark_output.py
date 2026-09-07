"""Benchmark harness output contract.

The harness records; the analysis script aggregates. That split only holds if
the raw file and the manifest between them carry everything an aggregate could
need — a column dropped here is a measurement that cannot be recovered without
re-running the experiment.

These tests assert the shape of the handoff, not any latency figure. They do not
need the IEEE-CIS data: a run directory is synthesised from the harness's own
schema and fed to the analysis script's loader.
"""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import analyze_benchmark
import benchmark

# Every column the analysis step needs to reconstruct latency distributions,
# ordering effects, warmup exclusion and accuracy-versus-exact-TreeSHAP.
REQUIRED_COLUMNS = {
    "run_id", "rep", "strategy", "order_index", "warmup",
    "tx_id", "infer_ns", "shap_ns", "shap_values",
}


# ── The raw record schema ─────────────────────────────────────────────────────

def test_schema_carries_everything_analysis_needs():
    columns = {field.name for field in benchmark.RECORD_SCHEMA}
    assert REQUIRED_COLUMNS <= columns, f"missing: {sorted(REQUIRED_COLUMNS - columns)}"


def test_monotonic_endpoints_accompany_every_duration():
    """Durations must be checkable against the timestamps they came from."""
    columns = {field.name for field in benchmark.RECORD_SCHEMA}
    assert {"infer_start_ns", "infer_end_ns", "shap_start_ns", "shap_end_ns"} <= columns


def test_shap_vector_is_a_float_list():
    field = benchmark.RECORD_SCHEMA.field("shap_values")
    assert pa.types.is_list(field.type)
    assert pa.types.is_floating(field.type.value_type)
    assert field.nullable, "a strategy that errored records no vector"


def test_records_hold_no_feature_values():
    """The raw file must not become a copy of the un-redistributable dataset.

    Transactions are referenced by id; only model outputs are stored.
    """
    columns = {field.name for field in benchmark.RECORD_SCHEMA}
    assert not (columns & set(benchmark.FEATURES))
    assert "features" not in columns and "feature_vector" not in columns


def test_every_schema_column_is_actually_filled():
    """A column nobody writes is a measurement missing from every run.

    Adding the deferred-explanation columns to the schema without filling them
    here broke the first run that used them, and pyarrow's error named the column
    but not the cause. The harness fills a column either directly or as one of
    DEFERRED_COLUMNS, and this pins that the two sets cover the schema.
    """
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "benchmark.py").read_text()
    written = set()
    for node in ast.walk(ast.parse(source)):
        # batch["column"].append(...)
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id == "batch" and isinstance(node.slice, ast.Constant)):
            written.add(node.slice.value)

    columns = {field.name for field in benchmark.RECORD_SCHEMA}
    covered = written | set(benchmark.DEFERRED_COLUMNS)
    assert columns - covered == set(), f"schema columns never filled: {columns - covered}"
    assert covered - columns == set(), f"filled columns not in the schema: {covered - columns}"


def test_deferred_columns_are_all_nullable():
    """The synchronous harness writes null for each of them."""
    for name in benchmark.DEFERRED_COLUMNS:
        assert benchmark.RECORD_SCHEMA.field(name).nullable


def test_importing_the_harness_does_not_run_it(capsys):
    """The harness has to be importable for tests and for the analysis script.

    It used to execute the whole benchmark at module level, which made any
    inspection of it a full measurement run — and impossible without the
    dataset. Reloading re-runs the module top level, so this fails if any
    measurement, artifact load or dataset read creeps back out of main().
    """
    import importlib

    importlib.reload(benchmark)
    assert capsys.readouterr().out == ""
    assert callable(benchmark.main)


# ── Experiment design ─────────────────────────────────────────────────────────
# The design is defaulted so that a run is comparable by default rather than
# only when invoked carefully. These pin the defaults, so weakening one is a
# deliberate edit with a failing test attached.

def test_design_defaults():
    args = benchmark.parse_args([])
    assert args.reps >= 5, "a single pass cannot separate strategy cost from machine state"
    assert args.warmup == 50
    assert args.no_shuffle is False
    assert args.allow_degraded is False


def test_warmup_is_fixed_regardless_of_the_timed_transaction_cap():
    """kernel runs fewer timed transactions, but must not get less warming.

    A warmup that shrank with the cap would hand each strategy a different
    amount of cache warming — the very confound warmup exists to remove.
    """
    full = benchmark.block_sequence(50, 100)
    capped = benchmark.block_sequence(50, 20)
    assert sum(1 for _, warm in full if warm) == 50
    assert sum(1 for _, warm in capped if warm) == 50
    assert sum(1 for _, warm in capped if not warm) == 20


def test_warmup_rows_cycle_within_the_available_transactions():
    rows = [row for row, warm in benchmark.block_sequence(50, 20) if warm]
    assert max(rows) < 20
    assert rows[:3] == [0, 1, 2] and rows[20] == 0


def test_warmup_precedes_the_timed_rows_and_is_flagged():
    sequence = benchmark.block_sequence(3, 5)
    assert [warm for _, warm in sequence] == [True] * 3 + [False] * 5
    assert [row for row, _ in sequence[3:]] == [0, 1, 2, 3, 4]


def test_block_sequence_is_empty_without_transactions():
    assert benchmark.block_sequence(50, 0) == []


def test_execution_order_is_shuffled_per_rep_and_seeded():
    order = benchmark.build_execution_order(benchmark.STRATEGIES, 5, seed=7)
    assert len(order) == 5
    assert all(sorted(rep) == sorted(benchmark.STRATEGIES) for rep in order), (
        "every rep must run every strategy exactly once"
    )
    assert len({tuple(rep) for rep in order}) > 1, "reps must not share one fixed order"
    assert order == benchmark.build_execution_order(benchmark.STRATEGIES, 5, seed=7)
    assert order != benchmark.build_execution_order(benchmark.STRATEGIES, 5, seed=8)


def test_execution_order_can_be_left_unshuffled():
    order = benchmark.build_execution_order(benchmark.STRATEGIES, 3, seed=7, shuffle=False)
    assert order == [benchmark.STRATEGIES] * 3


# ── Measurement conditions ────────────────────────────────────────────────────

def _power(**overrides):
    state = {"captured": True, "on_ac_power": True, "low_power_mode": False,
             "throttled": False}
    state.update(overrides)
    return state


def test_good_conditions_pass_and_are_recorded_as_observations():
    result = benchmark.check_conditions(_power(), [0.4, 0.3, 0.3], 12, max_load=3.0)
    assert result["all_passed"] and result["failed"] == []
    assert result["checks"]["on_ac_power"]["observed"] is True
    assert result["checks"]["machine_otherwise_idle"]["observed"] == 0.4
    assert "mains power" in result["note"] and "throttl" in result["note"]


@pytest.mark.parametrize("power, load, expected", [
    (_power(on_ac_power=False), [0.4, 0.3, 0.3], "on_ac_power"),
    (_power(low_power_mode=True), [0.4, 0.3, 0.3], "low_power_mode_off"),
    (_power(throttled=True), [0.4, 0.3, 0.3], "not_thermally_throttled"),
    (_power(), [9.0, 8.0, 7.0], "machine_otherwise_idle"),
])
def test_each_degraded_condition_is_caught(power, load, expected):
    result = benchmark.check_conditions(power, load, 12, max_load=3.0)
    assert result["failed"] == [expected]
    assert result["all_passed"] is False


def test_load_check_is_inclusive_at_the_threshold():
    result = benchmark.check_conditions(_power(), [3.0, 1.0, 1.0], 12, max_load=3.0)
    assert result["checks"]["machine_otherwise_idle"]["passed"] is True


def test_conditions_note_is_recorded_even_where_power_cannot_be_read():
    """Linux and CI have no pmset; the note and the load check still apply."""
    result = benchmark.check_conditions({"captured": False}, [0.2, 0.2, 0.2], 4, max_load=1.0)
    assert set(result["checks"]) == {"machine_otherwise_idle"}
    assert result["note"] == benchmark.CONDITIONS_NOTE


# ── Configuration recording ───────────────────────────────────────────────────

@pytest.mark.parametrize("name", [
    "exact_tree", "reduced_tree_50", "reduced_tree_100", "reduced_tree_200",
    "feature_sampled", "kernel_200", "kernel_500", "async_posthoc",
])
def test_every_strategy_reports_its_resolved_config(name, synthetic_model, background,
                                                    predict_fn):
    """Manifests read parameters off the instance, so none may be unreportable."""
    from shap_strategies import load_strategy

    strategy = load_strategy(name, model=synthetic_model, background_data=background,
                             predict_fn=predict_fn)
    config = strategy.config()
    assert config["class"] == type(strategy).__name__
    assert isinstance(config["params"], dict) and config["params"], f"{name} reports no params"
    json.dumps(config)  # must survive the manifest round trip


def test_seeded_strategies_record_the_background_they_drew(synthetic_model, background,
                                                           predict_fn):
    """The seed alone does not pin the sub-sample; the drawn rows' digest does.

    Recorded under the same keys by every strategy that reduces a background, so
    "which rows did this explain against?" has one answer shape in the manifest.
    """
    from shap_strategies import load_strategy

    for name in ("reduced_tree_50", "reduced_tree_100", "kernel_200", "kernel_500"):
        params = load_strategy(name, model=synthetic_model, background_data=background,
                               predict_fn=predict_fn).config()["params"]
        assert params["seed"] == 42
        assert params["background_summary"] == "subsample"
        assert len(params["background_indices_sha256"]) == 64


# ── The manifest / records handoff ────────────────────────────────────────────

def _write_run(run_dir, rows, *, run_id="testrun", status="complete", tamper_rows=None,
               warmup_per_block=None, blocks=None, throttled=False):
    """Synthesise a run directory in the harness's own output format.

    The manifest is derived from the rows so the fixture is self-consistent by
    default; the keyword arguments exist to break that consistency on purpose.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    batch = {field.name: [row.get(field.name) for row in rows]
             for field in benchmark.RECORD_SCHEMA}
    records_path = run_dir / "records.parquet"
    pq.write_table(pa.table(batch, schema=benchmark.RECORD_SCHEMA), records_path)

    counts, order = {}, {}
    for row in rows:
        entry = counts.setdefault((row["rep"], row["strategy"]), {"warmup": 0, "timed": 0})
        entry["warmup" if row["warmup"] else "timed"] += 1
        rep_order = order.setdefault(str(row["rep"]), [])
        if row["strategy"] not in rep_order:
            rep_order.append(row["strategy"])

    import hashlib
    manifest = {
        "schema_version": benchmark.SCHEMA_VERSION,
        "run_id": run_id,
        "status": status,
        "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:00:10+00:00",
        "config": {
            "strategies": sorted({row["strategy"] for row in rows}),
            "reps": len(order),
            "warmup_per_block": (warmup_per_block if warmup_per_block is not None
                                 else max(c["warmup"] for c in counts.values())),
            "transactions_per_block": {name: c["timed"] for (_, name), c in counts.items()},
            "shuffle_strategy_order": True,
            "execution_order": order,
            "n_features": 39,
            "order_seed": 7,
        },
        "measurement_conditions": {
            "note": benchmark.CONDITIONS_NOTE,
            "checks": {"on_ac_power": {"expected": True, "observed": True, "passed": True}},
            "all_passed": True, "failed": [], "waived": False,
        },
        "blocks": blocks if blocks is not None else [
            {"block_index": i, "rep": rep, "strategy": name, "position_in_rep": 0,
             "warmup": c["warmup"], "timed": c["timed"], "wall_start": "2026-01-01T00:00:00Z",
             "duration_ns": 1_000_000, "load_average_at_start": [0.5, 0.4, 0.3],
             "thermal_at_end": {"captured": True, "throttled": throttled}}
            for i, ((rep, name), c) in enumerate(counts.items())
        ],
        "dataset": {"encoded_matrix": {"shape": [2, 39], "sha256": "0" * 64}},
        "environment": {"git": {"commit_short": "abc1234", "dirty": False},
                        "libraries": {"shap": "0.52.0"}, "hardware": {"machine": "arm64"}},
        "records": {
            "path": "records.parquet",
            "columns": [f.name for f in benchmark.RECORD_SCHEMA],
            "rows": tamper_rows if tamper_rows is not None else len(rows),
            "sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _row(**overrides):
    row = {field.name: None for field in benchmark.RECORD_SCHEMA}
    row.update({
        "run_id": "testrun", "rep": 0, "strategy": "exact_tree", "order_index": 0,
        "block_index": 0, "within_block_index": 0, "warmup": False, "tx_id": 1,
        "tx_row": 0, "wall_start_ns": 1, "infer_start_ns": 1, "infer_end_ns": 2,
        "shap_start_ns": 2, "shap_end_ns": 12, "infer_ns": 1, "shap_ns": 10,
        "strategy_reported_ms": 0.01, "score": 0.5, "shap_values": [0.0] * 39,
        "error": None,
    })
    row.update(overrides)
    return row


def _block(strategy, rep=0, warmup=1, timed=1, start=0):
    """A coherent block's worth of rows: `warmup` flagged rows then `timed` rows."""
    rows = []
    for i in range(warmup + timed):
        rows.append(_row(rep=rep, strategy=strategy, order_index=start + i,
                         within_block_index=i, warmup=i < warmup, tx_id=i + 1))
    return rows


def test_analysis_loads_a_recorded_run(tmp_path):
    run_dir = tmp_path / "20260101T000000Z-aaaaaa"
    _write_run(run_dir, _block("exact_tree", start=0) + _block("kernel_200", start=2))

    manifest, table = analyze_benchmark.load_run(run_dir)
    assert manifest["run_id"] == "testrun"
    assert table.num_rows == 4
    assert analyze_benchmark.check(manifest, table, run_dir) == []


def test_analysis_separates_warmup_from_measured(tmp_path):
    run_dir = tmp_path / "run"
    _write_run(run_dir, _block("exact_tree", warmup=1, timed=2))

    manifest, table = analyze_benchmark.load_run(run_dir)
    entry = next(e for e in analyze_benchmark.inventory(manifest, table)
                 if e["strategy"] == "exact_tree")
    assert (entry["records"], entry["warmup"], entry["measured"]) == (3, 1, 2)
    assert entry["vector_len"] == 39


def test_analysis_audits_the_warmup_count_of_every_block(tmp_path):
    """The point of flagging warmup instead of dropping it: it can be checked.

    A block holding fewer warmup rows than the manifest declares means some
    cold-cache calls are sitting in the measured set.
    """
    run_dir = tmp_path / "run"
    _write_run(run_dir, _block("exact_tree", warmup=2, timed=2), warmup_per_block=50)

    manifest, table = analyze_benchmark.load_run(run_dir)
    problems = analyze_benchmark.check(manifest, table, run_dir)
    assert any("warmup" in p and "50" in p for p in problems)


def test_analysis_notices_a_block_that_never_ran(tmp_path):
    """An interrupted run must not pass as a complete one."""
    run_dir = tmp_path / "run"
    manifest = _write_run(run_dir, _block("exact_tree"))
    manifest["config"]["execution_order"]["0"].append("kernel_200")
    (run_dir / "manifest.json").write_text(json.dumps(manifest))

    manifest, table = analyze_benchmark.load_run(run_dir)
    assert any("kernel_200" in p and "no records" in p
               for p in analyze_benchmark.check(manifest, table, run_dir))


def test_analysis_notices_a_missing_block_log(tmp_path):
    run_dir = tmp_path / "run"
    _write_run(run_dir, _block("exact_tree") + _block("kernel_200", start=2),
               blocks=[{"block_index": 0, "rep": 0, "strategy": "exact_tree",
                        "position_in_rep": 0, "warmup": 1, "timed": 1,
                        "wall_start": "2026-01-01T00:00:00Z", "duration_ns": 1,
                        "thermal_at_end": {"throttled": False}}])

    manifest, table = analyze_benchmark.load_run(run_dir)
    assert any("blocks" in p for p in analyze_benchmark.check(manifest, table, run_dir))


def test_analysis_surfaces_blocks_measured_while_throttled(tmp_path):
    """The conditions note is only worth anything if a violation is reported."""
    run_dir = tmp_path / "run"
    _write_run(run_dir, _block("exact_tree"), throttled=True)

    manifest, _ = analyze_benchmark.load_run(run_dir)
    throttled = analyze_benchmark.throttled_blocks(manifest)
    assert [b["strategy"] for b in throttled] == ["exact_tree"]


def test_no_throttled_blocks_in_a_clean_run(tmp_path):
    run_dir = tmp_path / "run"
    _write_run(run_dir, _block("exact_tree"))

    manifest, _ = analyze_benchmark.load_run(run_dir)
    assert analyze_benchmark.throttled_blocks(manifest) == []


def test_analysis_rejects_a_manifest_that_disagrees_with_its_records(tmp_path):
    """A truncated or swapped raw file must fail loudly, not average quietly."""
    run_dir = tmp_path / "run"
    _write_run(run_dir, _block("exact_tree"), tamper_rows=99)

    manifest, table = analyze_benchmark.load_run(run_dir)
    problems = analyze_benchmark.check(manifest, table, run_dir)
    assert any("rows" in p for p in problems)


def test_analysis_rejects_an_unfinished_run(tmp_path):
    run_dir = tmp_path / "run"
    _write_run(run_dir, _block("exact_tree"), status="running")

    manifest, table = analyze_benchmark.load_run(run_dir)
    assert any("status" in p for p in analyze_benchmark.check(manifest, table, run_dir))


def test_analysis_rejects_records_from_another_run(tmp_path):
    run_dir = tmp_path / "run"
    rows = _block("exact_tree")
    for row in rows:
        row["run_id"] = "somebody_elses_run"
    _write_run(run_dir, rows, run_id="testrun")

    manifest, table = analyze_benchmark.load_run(run_dir)
    assert any("run_id" in p for p in analyze_benchmark.check(manifest, table, run_dir))
