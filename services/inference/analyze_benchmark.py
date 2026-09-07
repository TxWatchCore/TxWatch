"""
Load a benchmark run and report what is in it — the downstream half of the
harness split.

benchmark.py records raw per-transaction rows and a manifest; every aggregate
lives here, so the same run can be re-analysed without re-measuring. This is
currently a stub: it loads a run, reports the measurement conditions, checks the
raw file against its manifest — including that every block holds exactly the
declared number of warmup records, so the exclusion can be audited rather than
taken on trust — and prints the record inventory.

For an `async_lag` run it also reports the deliverable that turns "the
explanation arrives shortly after the response" into a measurement: the
dispatch-to-completion distribution at p50/p95/p99 with bootstrap confidence
intervals, split into queueing and computation. Strategy-latency percentiles and
MAE versus exact TreeSHAP come next and will read the same two files.

    python analyze_benchmark.py                             # newest run
    python analyze_benchmark.py docs/benchmark_runs/<run_id>
    python analyze_benchmark.py --blocks                    # per-block timeline
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Bootstrap settings. Fixed, so two people analysing the same run get the same
# interval; recorded in the printed output so a quoted figure is reproducible.
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 12345
CI_LEVEL = 0.95

SERVICE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SERVICE_DIR.parents[1]
RUNS_DIR = REPO_ROOT / "docs" / "benchmark_runs"


def newest_run(runs_dir: Path) -> Path:
    runs = [p for p in runs_dir.glob("*/manifest.json")]
    if not runs:
        raise SystemExit(f"no runs under {runs_dir}. Record one with: python benchmark.py")
    return max(runs, key=lambda p: p.stat().st_mtime).parent


def load_run(run_dir: Path) -> tuple[dict, pa.Table]:
    """Read the manifest and the raw records, verifying they belong together."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} not found — is {run_dir} a benchmark run?")
    manifest = json.loads(manifest_path.read_text())

    records_path = run_dir / manifest["records"]["path"]
    if not records_path.exists():
        raise SystemExit(f"manifest names {records_path.name}, which is not in {run_dir}")
    table = pq.read_table(records_path)
    return manifest, table


def block_counts(table) -> dict[tuple[int, str], dict[str, int]]:
    """Warmup and timed record counts for each (rep, strategy) block."""
    counts = {}
    for rep, strategy, warmup in zip(table.column("rep").to_pylist(),
                                     table.column("strategy").to_pylist(),
                                     table.column("warmup").to_pylist()):
        entry = counts.setdefault((rep, strategy), {"warmup": 0, "timed": 0})
        entry["warmup" if warmup else "timed"] += 1
    return counts


def check(manifest: dict, table, run_dir: Path) -> list[str]:
    """Cross-check the raw file against the manifest.

    A manifest that disagrees with its records means one of the two was edited,
    truncated or swapped, which would silently poison every later aggregate.
    """
    problems = []
    records = manifest["records"]
    config = manifest["config"]

    if manifest.get("status") != "complete":
        problems.append(f"run status is {manifest.get('status')!r}, not 'complete'")

    if records.get("rows") is None:
        problems.append("manifest records no row count — the run did not finish closing out")
    elif records["rows"] != table.num_rows:
        problems.append(f"manifest says {records['rows']} rows, file has {table.num_rows}")

    expected_sha = records.get("sha256")
    if expected_sha:
        digest = hashlib.sha256((run_dir / records["path"]).read_bytes()).hexdigest()
        if digest != expected_sha:
            problems.append(f"records.parquet sha256 {digest[:12]} != manifest {expected_sha[:12]}")

    missing = set(records.get("columns", [])) - set(table.column_names)
    if missing:
        problems.append(f"columns missing from the raw file: {sorted(missing)}")

    run_ids = set(table.column("run_id").to_pylist())
    if run_ids != {manifest["run_id"]}:
        problems.append(f"records carry run_ids {sorted(run_ids)}, manifest is {manifest['run_id']}")

    # Warmup exclusion has to be auditable, which means every block must hold
    # exactly the declared warmup count. A block short of it would have its
    # cold-cache calls silently averaged in as measurements.
    expected_warmup = config.get("warmup_per_block")
    expected_timed = config.get("transactions_per_block") or {}
    counts = block_counts(table)
    expected_blocks = {(rep, name)
                       for rep, names in (config.get("execution_order") or {}).items()
                       for name in names}
    expected_blocks = {(int(rep), name) for rep, name in expected_blocks}
    for key in sorted(expected_blocks - set(counts)):
        problems.append(f"rep {key[0]} {key[1]}: block declared in the manifest but has no records")
    for (rep, name), got in sorted(counts.items()):
        if expected_warmup is not None and got["warmup"] != expected_warmup:
            problems.append(f"rep {rep} {name}: {got['warmup']} warmup records, "
                            f"manifest declares {expected_warmup}")
        if name in expected_timed and got["timed"] != expected_timed[name]:
            problems.append(f"rep {rep} {name}: {got['timed']} timed records, "
                            f"manifest declares {expected_timed[name]}")

    blocks = manifest.get("blocks") or []
    if blocks and len(blocks) != len(counts):
        problems.append(f"manifest logs {len(blocks)} blocks, records hold {len(counts)}")

    return problems


def throttled_blocks(manifest: dict) -> list[dict]:
    """Blocks whose thermal sample showed throttling — the conditions note's teeth."""
    return [b for b in manifest.get("blocks") or []
            if (b.get("thermal_at_end") or {}).get("throttled")]


# ── Distributions ─────────────────────────────────────────────────────────────
def percentile_ci(values, q: float, resamples: int = BOOTSTRAP_RESAMPLES,
                  seed: int = BOOTSTRAP_SEED, level: float = CI_LEVEL) -> dict | None:
    """A percentile and a bootstrap confidence interval for it.

    A p99 from 200 samples is a point estimate with real uncertainty around it,
    and quoting it bare invites a reader to treat it as exact. The interval is a
    percentile bootstrap: resample the observations with replacement, take the
    same percentile of each resample, and report the middle `level` of those.

    Returns None for an empty sample rather than a misleading zero.
    """
    sample = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if sample.size == 0:
        return None

    point = float(np.percentile(sample, q))
    if sample.size == 1:
        # One observation carries no information about spread; say so instead of
        # printing a zero-width interval that looks like precision.
        return {"n": 1, "percentile": q, "value": point, "ci_low": None, "ci_high": None,
                "ci_level": level, "resamples": 0, "seed": seed}

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, sample.size, size=(resamples, sample.size))
    stats = np.percentile(sample[draws], q, axis=1)
    tail = (1.0 - level) / 2.0
    return {
        "n": int(sample.size),
        "percentile": q,
        "value": point,
        "ci_low": float(np.percentile(stats, tail * 100)),
        "ci_high": float(np.percentile(stats, (1.0 - tail) * 100)),
        "ci_level": level,
        "resamples": resamples,
        "seed": seed,
    }


def measured_column(table, column: str, strategy: str | None = None) -> list:
    """Values of one column over the measured (non-warmup, error-free) records."""
    rows = table.select(["strategy", "warmup", "error", column]).to_pylist()
    return [row[column] for row in rows
            if not row["warmup"] and not row["error"] and row[column] is not None
            and (strategy is None or row["strategy"] == strategy)]


def lag_distribution(table) -> dict:
    """The deliverable: when a deferred explanation actually becomes available.

    Reported for the whole lag (enqueue to completion) and for its two parts, so
    a slow figure can be attributed to queueing or to the computation rather than
    left ambiguous.
    """
    summary = {}
    for name, column in (("lag", "lag_ns"),
                         ("dispatch_wait", "dispatch_wait_ns"),
                         ("deferred_compute", "deferred_compute_ns")):
        values = [v / 1e6 for v in measured_column(table, column)]  # ns → ms
        summary[name] = {q: percentile_ci(values, q) for q in (50, 95, 99)}
        summary[name]["n"] = len(values)
        summary[name]["max"] = max(values) if values else None
    depth = measured_column(table, "inflight_at_dispatch")
    summary["inflight_at_dispatch"] = {
        "max": max(depth) if depth else None,
        "mean": round(sum(depth) / len(depth), 2) if depth else None,
    }
    summary["workers"] = sorted({w for w in measured_column(table, "worker")})
    return summary


def inventory(manifest: dict, table) -> list[dict]:
    """Per-strategy record counts. Counting only — no latency maths here yet."""
    rows = table.select(["strategy", "warmup", "error", "shap_values"]).to_pylist()
    per_strategy = {}
    for name in manifest["config"]["strategies"]:
        per_strategy[name] = {"strategy": name, "records": 0, "warmup": 0,
                              "measured": 0, "errors": 0, "vector_len": None}
    for row in rows:
        entry = per_strategy.setdefault(
            row["strategy"],
            {"strategy": row["strategy"], "records": 0, "warmup": 0, "measured": 0,
             "errors": 0, "vector_len": None},
        )
        entry["records"] += 1
        entry["warmup" if row["warmup"] else "measured"] += 1
        if row["error"]:
            entry["errors"] += 1
        elif entry["vector_len"] is None and row["shap_values"] is not None:
            entry["vector_len"] = len(row["shap_values"])
    return list(per_strategy.values())


def _fmt(entry: dict | None) -> str:
    if entry is None:
        return "          no data"
    if entry["ci_low"] is None:
        return f"{entry['value']:>8.2f} ms  (single observation, no interval)"
    return (f"{entry['value']:>8.2f} ms  95% CI [{entry['ci_low']:.2f}, "
            f"{entry['ci_high']:.2f}]")


def print_lag_report(manifest: dict, table) -> None:
    """The Step 3 deliverable: what "explanation available shortly after" means."""
    summary = lag_distribution(table)
    lag = summary["lag"]
    print("\ndeferred explanation lag — enqueue to SHAP completion")
    print(f"  n={lag['n']} measured, concurrency="
          f"{manifest['config'].get('concurrency')}, "
          f"worker(s)={summary['workers'] or ['-']}")
    if not lag["n"]:
        print("  no completed deferred explanations in this run")
        return
    for q in (50, 95, 99):
        print(f"  p{q:<3}{_fmt(lag[q])}")
    print(f"  max     {lag['max']:>8.2f} ms")
    print(f"  of which queueing (enqueue → task start): p50 "
          f"{summary['dispatch_wait'][50]['value']:.2f} ms, p95 "
          f"{summary['dispatch_wait'][95]['value']:.2f} ms")
    print(f"           computation (task start → done):  p50 "
          f"{summary['deferred_compute'][50]['value']:.2f} ms, p95 "
          f"{summary['deferred_compute'][95]['value']:.2f} ms")
    depth = summary["inflight_at_dispatch"]
    print(f"  in-flight explanations at enqueue: mean {depth['mean']}, max {depth['max']}")
    print(f"  intervals: percentile bootstrap, {lag[50]['resamples']} resamples, "
          f"seed {lag[50]['seed']}")
    p95 = lag[95]
    print(f"\n  => the explanation is available {p95['value']:.0f} ms after the response "
          f"at p95 (95% CI {p95['ci_low']:.0f}–{p95['ci_high']:.0f} ms),")
    print(f"     {lag[50]['value']:.0f} ms at p50. Measured from enqueue, which precedes "
          "the response write, so these are upper bounds.")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", nargs="?", type=Path, default=None,
                   help="run directory (default: newest under docs/benchmark_runs)")
    p.add_argument("--blocks", action="store_true",
                   help="list every (rep, strategy) block with its timestamp and duration")
    args = p.parse_args(argv)

    run_dir = (args.run_dir or newest_run(RUNS_DIR)).resolve()
    manifest, table = load_run(run_dir)

    env = manifest["environment"]
    cfg = manifest["config"]
    print(f"run        {manifest['run_id']}  ({manifest['status']})")
    print(f"recorded   {manifest['started_at']} → {manifest['finished_at']}")
    print(f"commit     {env['git']['commit_short']}"
          f"{' (DIRTY TREE)' if env['git']['dirty'] else ''}  "
          f"shap {env['libraries']['shap']}  {env['hardware']['machine']}")
    power = env.get("power_at_start", {})
    if power.get("captured"):
        print(f"power      ac={power['on_ac_power']} battery={power['battery_percent']}% "
              f"low_power_mode={power['low_power_mode']}")
    print(f"kind       {manifest.get('run_kind', 'strategy_latency')}")
    print(f"config     {cfg['reps']} rep(s), {cfg['warmup_per_block']} warmup/block, "
          f"{cfg['n_features']} features, order_seed={cfg['order_seed']}, "
          f"shuffled={cfg['shuffle_strategy_order']}")
    print(f"dataset    {manifest['dataset']['encoded_matrix']['shape']} "
          f"matrix sha256 {manifest['dataset']['encoded_matrix']['sha256'][:12]}")
    print(f"records    {table.num_rows} rows × {table.num_columns} cols")

    # Conditions first: it is the question a reader asks before they trust any
    # number below, and the answer is a recorded observation, not a claim.
    conditions = manifest.get("measurement_conditions") or {}
    if conditions:
        checks = conditions.get("checks", {})
        failed = conditions.get("failed") or []
        verdict = "all checks passed" if not failed else f"FAILED: {', '.join(failed)}"
        if conditions.get("waived"):
            verdict += " (waived with --allow-degraded)"
        print(f"conditions {verdict}")
        for name, entry in checks.items():
            print(f"           {'ok  ' if entry['passed'] else 'FAIL'} {name}: "
                  f"observed {entry['observed']}, expected {entry['expected']}")
        throttled = throttled_blocks(manifest)
        if throttled:
            print(f"           FAIL thermal throttling during {len(throttled)} block(s): "
                  f"{sorted({b['strategy'] for b in throttled})}")
        elif manifest.get("blocks"):
            print(f"           ok   no throttling sampled at any of "
                  f"{len(manifest['blocks'])} block boundaries")
    print()

    print(f"{'strategy':<18}{'records':>9}{'warmup':>8}{'measured':>10}"
          f"{'errors':>8}{'vector':>8}")
    for entry in inventory(manifest, table):
        print(f"{entry['strategy']:<18}{entry['records']:>9}{entry['warmup']:>8}"
              f"{entry['measured']:>10}{entry['errors']:>8}"
              f"{entry['vector_len'] if entry['vector_len'] is not None else '-':>8}")

    if manifest.get("run_kind") == "async_lag":
        print_lag_report(manifest, table)

    if args.blocks:
        print(f"\n{'#':>3} {'rep':>4} {'pos':>4} {'strategy':<18}{'started':<26}"
              f"{'duration_s':>11}{'load1':>7}")
        for block in manifest.get("blocks") or []:
            load = block.get("load_average_at_start") or [None]
            print(f"{block['block_index']:>3} {block['rep']:>4} {block['position_in_rep']:>4} "
                  f"{block['strategy']:<18}{block['wall_start']:<26}"
                  f"{block['duration_ns'] / 1e9:>11.2f}{load[0] if load[0] is not None else '-':>7}")

    problems = check(manifest, table, run_dir)
    if problems:
        print("\nFAILED consistency checks:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print("\nmanifest and records agree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
