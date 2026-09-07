"""
Measure how long after the response an async_posthoc explanation is available.

async_posthoc's whole trade is "no SHAP on the hot path, explanation shortly
after". The first half is measurable in-process and benchmark.py already records
it. The second half is a property of the serving framework — when Starlette runs
the background task, on which worker, and behind how much other work — so it can
only be measured against a real sidecar. This drives one.

The sidecar records each deferred computation's enqueue, task-start and
completion instants (services/inference/async_lag.py, exposed at GET /shap_lag).
This script generates the requests, joins the server's lag log onto them by
transaction id, and writes the same run format benchmark.py writes, so
analyze_benchmark.py computes the distribution.

    # terminal 1
    cd services/inference
    SHAP_STRATEGY=async_posthoc uvicorn main:app --port 8001

    # terminal 2
    python scripts/measure_async_lag.py --requests 200 --warmup 50

Writes ../../docs/benchmark_runs/<run_id>/{manifest.json,records.parquet}.
"""
import argparse
import json
import pickle
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR))

import benchmark  # noqa: E402  (the harness owns the record schema and provenance)

STRATEGY = "async_posthoc"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8001",
                   help="sidecar base URL (default: http://localhost:8001)")
    p.add_argument("--requests", "-n", type=int, default=200,
                   help="measured requests (default: 200)")
    p.add_argument("--warmup", type=int, default=benchmark.DEFAULT_WARMUP,
                   help="warmup requests, recorded and flagged rather than dropped "
                        f"(default: {benchmark.DEFAULT_WARMUP})")
    p.add_argument("--concurrency", type=int, default=1,
                   help="in-flight requests. 1 measures the lag a single transaction "
                        "sees; higher values make queueing visible (default: 1)")
    p.add_argument("--transactions", type=int, default=100,
                   help="distinct transactions to cycle through (default: 100)")
    p.add_argument("--timeout", type=float, default=60.0,
                   help="seconds to wait for outstanding explanations (default: 60)")
    p.add_argument("--max-load", type=float, default=None,
                   help="1-minute load average above which the machine is not idle "
                        f"(default: {benchmark.DEFAULT_MAX_LOAD_FRACTION} x logical CPUs)")
    p.add_argument("--allow-degraded", action="store_true",
                   help="measure even if the machine-condition checks fail; the failures "
                        "and the waiver are recorded")
    p.add_argument("--conditions-note", default=None,
                   help="extra text for the manifest's measurement-conditions note")
    p.add_argument("--out", type=Path, default=benchmark.RUNS_DIR,
                   help="directory to create the run under (default: docs/benchmark_runs)")
    p.add_argument("--run-id", default=None, help="override the generated run id")
    p.add_argument("--tag", default="async_lag", help="label appended to the run id")
    return p.parse_args(argv)


def server_identity(base_url: str, timeout: float = 10.0) -> dict:
    """Confirm the sidecar is up, deferring explanations, and exposing the lag log."""
    try:
        ready = requests.get(f"{base_url}/ready", timeout=timeout)
    except requests.RequestException as exc:
        raise SystemExit(
            f"cannot reach {base_url}: {exc}\nStart one with: "
            f"SHAP_STRATEGY={STRATEGY} uvicorn main:app --port 8001"
        ) from exc
    if ready.status_code != 200:
        raise SystemExit(f"{base_url}/ready returned HTTP {ready.status_code}: {ready.text[:200]}")

    identity = ready.json()
    if identity.get("shap_strategy") != STRATEGY:
        raise SystemExit(
            f"sidecar is running SHAP_STRATEGY={identity.get('shap_strategy')!r}. "
            f"There is no deferred explanation to measure unless it is {STRATEGY!r}."
        )

    lag = requests.get(f"{base_url}/shap_lag", timeout=timeout)
    if lag.status_code != 200:
        raise SystemExit(
            f"{base_url}/shap_lag returned HTTP {lag.status_code}. The sidecar predates "
            "the lag instrumentation, so its deferred explanations are unobservable."
        )
    return identity


def drive(base_url: str, plan: list[dict], concurrency: int, timeout: float) -> list[dict]:
    """POST /infer for every planned request, returning client-side timings.

    The transaction id is unique per request: it is the join key back to the
    server's lag log, so two requests may not share one.
    """
    # One session per thread: requests.Session is not thread-safe, and sharing
    # one would inject connection-pool contention into the very latency being
    # measured.
    local = threading.local()

    def session() -> requests.Session:
        if not hasattr(local, "session"):
            local.session = requests.Session()
        return local.session

    def one(item: dict) -> dict:
        payload = {"transaction_id": item["transaction_id"], "features": item["features"]}
        wall_start = time.time_ns()
        start = time.perf_counter_ns()
        try:
            resp = session().post(f"{base_url}/infer", json=payload, timeout=timeout)
            rtt = time.perf_counter_ns() - start
            resp.raise_for_status()
            body = resp.json()
            return {**item, "wall_start_ns": wall_start, "client_rtt_ns": rtt,
                    "score": float(body["risk_score"]),
                    "inference_ms": float(body["inference_ms"]),
                    "shap_ms": float(body["shap_ms"]),
                    "total_ms": float(body["total_ms"]),
                    "error": None}
        except (requests.RequestException, KeyError, ValueError) as exc:
            return {**item, "wall_start_ns": wall_start,
                    "client_rtt_ns": time.perf_counter_ns() - start,
                    "score": None, "inference_ms": None, "shap_ms": None,
                    "total_ms": None, "error": f"{type(exc).__name__}: {exc}"}

    if concurrency <= 1:
        return [one(item) for item in plan]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, plan))


def collect_lag(base_url: str, expected: int, timeout: float) -> tuple[dict, dict]:
    """Drain the server's lag log until every dispatched explanation has completed.

    Returns (records keyed by transaction id, final counters). Polling rather
    than sleeping a fixed interval: the point of the exercise is not knowing in
    advance how long the tail takes.
    """
    records, deadline = {}, time.monotonic() + timeout
    counters = {}
    while True:
        snapshot = requests.get(f"{base_url}/shap_lag", params={"drain": "true"},
                                timeout=timeout).json()
        counters = snapshot["counters"]
        for record in snapshot["records"]:
            records[record["transaction_id"]] = record
        if len(records) >= expected and counters["inflight"] == 0:
            return records, counters
        if time.monotonic() > deadline:
            print(f"  WARNING: {expected - len(records)} explanation(s) still outstanding "
                  f"after {timeout}s; recording what completed", file=sys.stderr)
            return records, counters
        time.sleep(0.05)


def main(argv=None) -> int:
    args = parse_args(argv)
    run_id = args.run_id or benchmark.make_run_id(args.tag)
    run_dir = Path(args.out).resolve() / run_id
    records_path = run_dir / "records.parquet"
    manifest_path = run_dir / "manifest.json"

    identity = server_identity(args.url)
    environment = benchmark.environment_provenance()
    cpu_count = environment["hardware"]["cpu_count_logical"]
    max_load = args.max_load if args.max_load is not None else round(
        benchmark.DEFAULT_MAX_LOAD_FRACTION * (cpu_count or 4), 2)
    conditions = benchmark.check_conditions(environment["power_at_start"],
                                            environment["load_average_at_start"],
                                            cpu_count, max_load)
    conditions["note"] += (
        " The sidecar under measurement shares this machine with the driver, so its "
        "own load is part of the measured system by construction."
    )
    if args.conditions_note:
        conditions["note"] += f" Operator note: {args.conditions_note}"
    conditions["waived"] = bool(conditions["failed"]) and args.allow_degraded

    print(f"Run {run_id}")
    print(f"  sidecar {args.url} — {identity}")
    for name, check in conditions["checks"].items():
        print(f"  {'ok  ' if check['passed'] else 'FAIL'} {name}: {check['observed']}")
    if conditions["failed"] and not args.allow_degraded:
        raise SystemExit(
            f"measurement conditions not met: {', '.join(conditions['failed'])}.\n"
            "Fix the machine state, or pass --allow-degraded to record a run that says "
            "so in its manifest."
        )
    if conditions["waived"]:
        print(f"  WAIVED: {', '.join(conditions['failed'])} (--allow-degraded)")

    # ── The requests ─────────────────────────────────────────────────────────
    print("Loading + encoding transactions...")
    encoders_path = benchmark.MODELS_DIR / "encoders_v3.pkl"
    with open(encoders_path, "rb") as f:
        encoders = pickle.load(f)
    X, tx_ids, dataset = benchmark.load_transactions(args.transactions, encoders)
    print(f"  matrix {X.shape}")

    plan = []
    for index, (tx_row, is_warmup) in enumerate(
            benchmark.block_sequence(args.warmup, args.requests)):
        row = tx_row % len(X)
        plan.append({
            "transaction_id": f"{run_id}-{index:06d}",
            "features": [float(v) for v in X[row]],
            "tx_row": row,
            "tx_id": int(tx_ids[row]),
            "warmup": is_warmup,
            "order_index": index,
            "within_block_index": index,
        })
    n_warmup = sum(1 for item in plan if item["warmup"])
    print(f"\nDriving {len(plan)} requests ({n_warmup} warmup) at concurrency "
          f"{args.concurrency}...")

    benchmark.claim_run_dir(run_dir)
    clock_start = {"perf_counter_ns_at_start": time.perf_counter_ns(),
                   "wall_time_ns_at_start": time.time_ns()}
    results = drive(args.url, plan, args.concurrency, args.timeout)
    request_errors = sum(1 for r in results if r["error"])
    print(f"  {len(results)} responses, {request_errors} errors")

    print("Waiting for deferred explanations to complete...")
    lag_records, counters = collect_lag(args.url, len(plan), args.timeout)
    print(f"  {len(lag_records)} lag records; server counters {counters}")

    # ── Write the raw records ────────────────────────────────────────────────
    batch = {field.name: [] for field in benchmark.RECORD_SCHEMA}
    unmatched = 0
    for result in results:
        lag = lag_records.get(result["transaction_id"])
        if lag is None:
            unmatched += 1
        error = result["error"] or (lag or {}).get("error") or (
            None if lag else "no lag record: explanation never completed")

        batch["run_id"].append(run_id)
        batch["rep"].append(0)
        batch["strategy"].append(STRATEGY)
        batch["order_index"].append(result["order_index"])
        batch["block_index"].append(0)
        batch["within_block_index"].append(result["within_block_index"])
        batch["warmup"].append(result["warmup"])
        batch["tx_id"].append(result["tx_id"])
        batch["tx_row"].append(result["tx_row"])
        batch["wall_start_ns"].append(result["wall_start_ns"])
        # The server's monotonic instants for the hot path are not visible to a
        # client, so these stay null; the server's millisecond figures below are
        # what it reported for the same request.
        batch["infer_start_ns"].append(None)
        batch["infer_end_ns"].append(None)
        batch["shap_start_ns"].append(None)
        batch["shap_end_ns"].append(None)
        batch["infer_ns"].append(
            round(result["inference_ms"] * 1e6) if result["inference_ms"] is not None else None)
        batch["shap_ns"].append(
            round(result["shap_ms"] * 1e6) if result["shap_ms"] is not None else None)
        batch["strategy_reported_ms"].append(result["total_ms"])
        batch["score"].append(result["score"])
        # async_posthoc returns no explanation in the response by design, and the
        # deferred values are not sent back to the caller, so there is no vector
        # to record here — only when it became available.
        batch["shap_values"].append(None)
        batch["error"].append(error)
        batch["dispatch_ns"].append((lag or {}).get("dispatch_ns"))
        batch["task_start_ns"].append((lag or {}).get("task_start_ns"))
        batch["completion_ns"].append((lag or {}).get("completion_ns"))
        batch["lag_ns"].append((lag or {}).get("lag_ns"))
        batch["dispatch_wait_ns"].append((lag or {}).get("dispatch_wait_ns"))
        batch["deferred_compute_ns"].append((lag or {}).get("deferred_compute_ns"))
        batch["inflight_at_dispatch"].append((lag or {}).get("inflight_at_dispatch"))
        batch["worker"].append((lag or {}).get("worker"))
        batch["client_rtt_ns"].append(result["client_rtt_ns"])

    pq.write_table(pa.table(batch, schema=benchmark.RECORD_SCHEMA), records_path)
    errors = sum(1 for value in batch["error"] if value)

    manifest = {
        "schema_version": benchmark.SCHEMA_VERSION,
        "run_id": run_id,
        "run_kind": "async_lag",
        "tag": args.tag,
        "status": "complete" if errors == 0 else "complete_with_errors",
        "started_at": datetime.fromtimestamp(
            clock_start["wall_time_ns_at_start"] / 1e9, timezone.utc).isoformat(
                timespec="seconds"),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "invocation": {
            "script": str(Path(__file__).resolve().relative_to(benchmark.REPO_ROOT)),
            "argv": sys.argv[1:] if argv is None else list(argv),
            "cwd": str(Path.cwd()),
        },
        "config": {
            "model_version": identity.get("model_version"),
            "features": benchmark.FEATURES,
            "n_features": len(benchmark.FEATURES),
            "strategies": [STRATEGY],
            "reps": 1,
            "warmup_per_block": n_warmup,
            "transactions_per_block": {STRATEGY: args.requests},
            "shuffle_strategy_order": False,
            "execution_order": {"0": [STRATEGY]},
            "order_seed": None,
            "subsample_seed": None,
            "concurrency": args.concurrency,
            "distinct_transactions": int(len(X)),
            "sidecar_url": args.url,
        },
        "clock": {
            "note": "dispatch_ns / task_start_ns / completion_ns come from the SIDECAR's "
                    "time.perf_counter_ns; client_rtt_ns and wall_start_ns come from this "
                    "driver. Durations are comparable across the two, instants are not. "
                    "lag_ns is measured from enqueue, which precedes the response write, "
                    "so it is an upper bound on time-after-response.",
            **clock_start,
            "perf_counter_ns_at_end": time.perf_counter_ns(),
            "wall_time_ns_at_end": time.time_ns(),
        },
        "measurement_conditions": conditions,
        "strategies": {STRATEGY: {"class": "AsyncPostHocSHAP", "params": {},
                                  "note": "configured by the running sidecar, not by this "
                                          "driver; see its startup log",
                                  "transactions_per_rep": args.requests}},
        "blocks": [],
        "dataset": dataset,
        "server": {"ready": identity, "lag_counters_at_end": counters},
        "environment": environment,
        "records": {
            "path": records_path.name,
            "format": "parquet",
            "columns": [f.name for f in benchmark.RECORD_SCHEMA],
            "rows": len(results),
            "bytes": records_path.stat().st_size,
            "sha256": benchmark.sha256_file(records_path),
        },
        "counts": {
            "records_written": len(results),
            "errors": errors,
            "blocks": 0,
            "request_errors": request_errors,
            "unmatched_requests": unmatched,
            "lag_records": len(lag_records),
        },
    }
    manifest["environment"]["power_at_end"] = benchmark.power_state()
    manifest["environment"]["load_average_at_end"] = benchmark.load_average()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    benchmark.seal_run(records_path, manifest_path)

    print(f"\n{len(results)} records, {errors} errors → {run_dir}")
    print(f"Analyse with: python analyze_benchmark.py {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
