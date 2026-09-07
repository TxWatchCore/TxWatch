"""
SHAP strategy benchmark harness for the v3 model — records, never aggregates.

This script measures and writes down; it does not summarise. Every timed
transaction becomes one row in a Parquet file, and every parameter that could
change the numbers goes into a JSON manifest beside it. Percentiles, MAE versus
exact TreeSHAP, and any comparison between strategies are the analysis script's
job (analyze_benchmark.py), because an aggregate baked in here can never be
recomputed a different way afterwards.

The experiment design is in the defaults, not left to whoever runs it: five
repetitions of the full strategy set, each with the strategy order shuffled by a
seeded RNG, and a fixed 50 warmup transactions per strategy per rep which are
recorded like any other row and flagged rather than dropped. Before timing
anything it checks that the machine is on mains power, not in low-power mode,
not throttling and otherwise idle, and records the observations.

    python benchmark.py                       # full run
    python benchmark.py --transactions 20 --reps 2 --warmup 10 --tag smoke

Writes ../../docs/benchmark_runs/<run_id>/{manifest.json,records.parquet}.

The raw file references transactions by TransactionID and stores model outputs
(score, SHAP values) only. It deliberately holds no feature values, so it is a
record of the experiment rather than a copy of the IEEE-CIS rows — which are not
redistributable (see README).
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as rt
import pyarrow as pa
import pyarrow.parquet as pq

from shap_strategies import SUBSAMPLE_SEED, load_strategy

# ── Paths ─────────────────────────────────────────────────────────────────────
# Resolved from this file, not the working directory: the harness writes output,
# and a run must land in the same place whether it was launched from the service
# directory or the repo root.
SERVICE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SERVICE_DIR.parents[1]
MODELS_DIR = REPO_ROOT / "ml" / "models"
DATA_DIR = REPO_ROOT / "ml" / "data"
RUNS_DIR = REPO_ROOT / "docs" / "benchmark_runs"

SCHEMA_VERSION = 1

STRATEGIES = [
    "exact_tree",
    "reduced_tree_50",
    "reduced_tree_100",
    "reduced_tree_200",
    "feature_sampled",
    "async_posthoc",
    # Two pinned KernelSHAP configurations rather than one arbitrary nsamples,
    # so its accuracy/latency trade-off is a curve instead of a single point.
    "kernel_200",
    "kernel_500",
]

# The kernel configurations cost nsamples × background_k model evaluations per
# transaction (20,000 and 50,000 here), so they get fewer transactions. Unequal
# n is fine as long as it is recorded — the analysis script reads the realised
# count per strategy from the records themselves.
KERNEL_STRATEGIES = [name for name in STRATEGIES if name.startswith("kernel")]
DEFAULT_CAPS = {name: 20 for name in KERNEL_STRATEGIES}

# The experimental design, defaulted rather than left to whoever runs it.
# Five reps because a single pass cannot separate a strategy's cost from the
# state of the machine while that pass happened to run; 50 warmup transactions
# because the first few calls into a fresh explainer pay one-off allocation and
# cache costs that belong to no strategy in particular.
DEFAULT_REPS = 5
DEFAULT_WARMUP = 50
# 1-minute load average above this fraction of the logical CPUs fails the
# "machine otherwise idle" check.
DEFAULT_MAX_LOAD_FRACTION = 0.25

# v3 feature contract (must match ml/training/train_v3.py)
RAW = ["TransactionDT", "TransactionAmt", "ProductCD", "card1", "card2", "card3",
       "card4", "card5", "card6", "addr1", "addr2", "dist1", "dist2",
       "P_emaildomain", "R_emaildomain"]
FEATURES = RAW + [f"M{i}" for i in range(1, 10)] + [f"D{i}" for i in range(1, 16)]
CATEGORICAL = {"ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
               *[f"M{i}" for i in range(1, 10)]}

# ── Raw record schema ─────────────────────────────────────────────────────────
# One row per timed transaction. Both the monotonic endpoints and the durations
# are stored: the durations are what the analysis reads, the endpoints are what
# lets a reader verify them or reconstruct the execution timeline.
RECORD_SCHEMA = pa.schema([
    ("run_id", pa.string()),
    ("rep", pa.int32()),
    ("strategy", pa.string()),
    # Position in the run's execution order — the whole point of recording it is
    # to be able to test for drift and ordering effects downstream.
    ("order_index", pa.int64()),
    ("block_index", pa.int32()),          # position of this (rep, strategy) block
    ("within_block_index", pa.int32()),   # position inside the block, warmup included
    ("warmup", pa.bool_()),
    ("tx_id", pa.int64()),                # IEEE-CIS TransactionID
    ("tx_row", pa.int32()),               # row in the encoded matrix
    ("wall_start_ns", pa.int64()),        # time.time_ns, for aligning with external logs
    ("infer_start_ns", pa.int64()),       # all *_ns below: time.perf_counter_ns (monotonic)
    ("infer_end_ns", pa.int64()),
    ("shap_start_ns", pa.int64()),
    ("shap_end_ns", pa.int64()),
    ("infer_ns", pa.int64()),
    ("shap_ns", pa.int64()),
    ("strategy_reported_ms", pa.float64()),  # the strategy's own timing, for cross-checking
    ("score", pa.float64()),
    ("shap_values", pa.list_(pa.float64())),  # ordered by feature index; null on error
    ("error", pa.string()),
    # ── Deferred-explanation columns ─────────────────────────────────────────
    # Null for every synchronous strategy. Populated by
    # scripts/measure_async_lag.py, which drives a live sidecar under
    # async_posthoc and joins the server's lag log onto its own requests. These
    # come from the SERVER's perf_counter; client_rtt_ns is the driver's. Both
    # are elapsed times and comparable as durations, but the instants are from
    # different processes and must never be subtracted across.
    ("dispatch_ns", pa.int64()),
    ("task_start_ns", pa.int64()),
    ("completion_ns", pa.int64()),
    ("lag_ns", pa.int64()),               # completion - dispatch: the headline figure
    ("dispatch_wait_ns", pa.int64()),     # task_start - dispatch: queueing
    ("deferred_compute_ns", pa.int64()),  # completion - task_start: computation
    ("inflight_at_dispatch", pa.int32()),
    ("worker", pa.string()),              # thread that ran it, i.e. the execution model
    ("client_rtt_ns", pa.int64()),        # driver-side round trip, for context
])

# The columns above that only a deferred-explanation run populates. This harness
# writes null for each of them; naming them in one place means adding a column to
# the schema without deciding what a synchronous run puts in it fails loudly at
# the first block rather than silently recording nulls.
DEFERRED_COLUMNS = (
    "dispatch_ns", "task_start_ns", "completion_ns", "lag_ns", "dispatch_wait_ns",
    "deferred_compute_ns", "inflight_at_dispatch", "worker", "client_rtt_ns",
)


# ── Provenance helpers ────────────────────────────────────────────────────────
def _sh(*cmd) -> str | None:
    """Run a command, returning stripped stdout or None if it fails."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip() or None
    except (subprocess.SubprocessError, OSError):
        return None


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_provenance(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path.relative_to(REPO_ROOT)), "present": False}
    stat = path.stat()
    return {
        "path": str(path.relative_to(REPO_ROOT)),
        "present": True,
        "bytes": stat.st_size,
        "sha256": sha256_file(path),
    }


def _library_versions() -> dict:
    import importlib

    names = ["numpy", "pandas", "shap", "lightgbm", "onnxruntime", "sklearn", "scipy",
             "pyarrow"]
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.import_module(name).__version__
        except Exception:
            versions[name] = None
    versions["scikit-learn"] = versions.pop("sklearn")
    return versions


def _total_ram_gb() -> float | None:
    try:
        return round(
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 2
        )
    except (ValueError, OSError, AttributeError):
        return None


def load_average() -> list[float] | None:
    return [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else None


def thermal_state() -> dict:
    """Thermal and throttling state — cheap enough to sample between blocks.

    macOS reports a CPU speed limit and a thermal warning level here once it
    starts throttling. Sampled per block, a throttle that began part way through
    a run shows up as the block where these strings change, instead of as an
    unexplained slowdown in the tail.
    """
    if platform.system() != "Darwin":
        return {"captured": False}
    therm = _sh("pmset", "-g", "therm")
    return {
        "captured": therm is not None,
        # No warning recorded is the healthy state; any speed-limit line here
        # means the numbers in this block were taken on a throttled machine.
        "throttled": ("CPU_Speed_Limit" in therm) if therm else None,
        "pmset_therm_raw": therm,
    }


def power_state() -> dict:
    """Power, thermal and power-management settings.

    A laptop on battery, in low-power mode, or thermally throttled produces
    slower and noisier latencies than the same machine on mains. Without this
    recorded, two runs that disagree cannot be told apart from two machines that
    disagree.
    """
    system = platform.system()
    if system != "Darwin":
        return {"platform": system, "captured": False,
                "note": "power state capture is implemented for macOS only"}

    batt = _sh("pmset", "-g", "batt")
    settings = _sh("pmset", "-g")
    thermal = thermal_state()

    percent = re.search(r"(\d+)%", batt) if batt else None
    low_power = re.search(r"lowpowermode\s+(\d)", settings) if settings else None
    return {
        "platform": system,
        "captured": True,
        "on_ac_power": ("AC Power" in batt) if batt else None,
        "battery_percent": int(percent.group(1)) if percent else None,
        "low_power_mode": bool(int(low_power.group(1))) if low_power else None,
        "throttled": thermal.get("throttled"),
        # Kept verbatim as well: the parsed fields above are a convenience, and
        # pmset's wording differs across macOS versions.
        "pmset_batt_raw": batt,
        "pmset_therm_raw": thermal.get("pmset_therm_raw"),
        # The authoritative dump of both power profiles: what "fixed power
        # settings" actually meant on this machine, rather than an assertion
        # that they were fixed.
        "pmset_custom_raw": _sh("pmset", "-g", "custom"),
    }


def environment_provenance() -> dict:
    dirty = _sh("git", "status", "--porcelain")
    return {
        "git": {
            "commit": _sh("git", "rev-parse", "HEAD"),
            "commit_short": _sh("git", "rev-parse", "--short", "HEAD"),
            "branch": _sh("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "describe": _sh("git", "describe", "--tags", "--always", "--dirty"),
            # True means the tree had uncommitted changes: the results are NOT
            # attributable to the commit above alone.
            "dirty": bool(dirty),
        },
        "runtime": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "pid": os.getpid(),
        },
        "libraries": _library_versions(),
        "hardware": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "cpu_brand": _sh("sysctl", "-n", "machdep.cpu.brand_string"),
            "cpu_count_logical": os.cpu_count(),
            "total_ram_gb": _total_ram_gb(),
        },
        "power_at_start": power_state(),
        "load_average_at_start": load_average(),
    }


# ── Measurement conditions ────────────────────────────────────────────────────
# The claim a reviewer will test first is not the randomisation, it is "was this
# laptop throttling or sharing the CPU?". So the harness states the conditions it
# expects, checks them, and records the observation — a failed check stops the
# run unless it is explicitly waived, and the waiver is recorded too.
CONDITIONS_NOTE = (
    "Timings were taken on mains power with the machine's power settings left at "
    "their AC-profile defaults (recorded verbatim in power_at_start.pmset_custom_raw), "
    "low-power mode off, no other interactive or batch load, and no sign of thermal "
    "throttling — no thermal warning level and no CPU speed limit reported by pmset — "
    "at any block boundary. The checks below "
    "were evaluated at run start; per-block thermal samples in `blocks` show whether "
    "the machine stayed in that state for the whole run."
)


def check_conditions(power: dict, load: list[float] | None, cpu_count: int | None,
                     max_load: float) -> dict:
    """Evaluate the measurement conditions the manifest claims.

    Each check carries what was observed, so a reviewer reads a measurement
    rather than an assertion.
    """
    checks = {}
    if power.get("captured"):
        checks["on_ac_power"] = {"expected": True, "observed": power.get("on_ac_power")}
        checks["low_power_mode_off"] = {"expected": False,
                                        "observed": power.get("low_power_mode")}
        checks["not_thermally_throttled"] = {"expected": False,
                                             "observed": power.get("throttled")}
    if load is not None:
        checks["machine_otherwise_idle"] = {
            "expected": f"1-minute load average <= {max_load}",
            "observed": load[0],
            "cpu_count_logical": cpu_count,
        }

    for name, check in checks.items():
        if name == "machine_otherwise_idle":
            check["passed"] = check["observed"] <= max_load
        else:
            check["passed"] = check["observed"] == check["expected"]

    return {
        "note": CONDITIONS_NOTE,
        "max_load_average": max_load,
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks.values()) if checks else None,
        "failed": [name for name, c in checks.items() if not c["passed"]],
    }


# ── Experiment structure ──────────────────────────────────────────────────────
def build_execution_order(strategies: list[str], reps: int, seed: int,
                          shuffle: bool = True) -> list[list[str]]:
    """The strategy order for each rep.

    Shuffled per rep from a seeded RNG so that a strategy's position in the run
    is not confounded with its measured latency: without this, whatever runs
    first pays every cold-cache cost for the whole run, and whatever runs last
    absorbs any thermal drift.
    """
    rng = random.Random(seed)
    order = []
    for _ in range(reps):
        names = list(strategies)
        if shuffle:
            rng.shuffle(names)
        order.append(names)
    return order


def block_sequence(warmup: int, n_transactions: int) -> list[tuple[int, bool]]:
    """(row, is_warmup) for one (rep, strategy) block.

    The warmup count is fixed per block and does not shrink when a strategy is
    capped to fewer timed transactions than that — the warmup rows cycle through
    whatever rows are available instead. A warmup that quietly varied with the
    cap would be a per-strategy difference in how much cache warming each one
    got, which is exactly the confound warmup exists to remove.
    """
    if n_transactions <= 0:
        return []
    return ([(i % n_transactions, True) for i in range(warmup)]
            + [(i, False) for i in range(n_transactions)])


# ── Dataset ───────────────────────────────────────────────────────────────────
def load_transactions(n_rows: int, encoders: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Encode the first `n_rows` transactions exactly as the serving path does.

    Returns (X, tx_ids, provenance). Selection is file order, which is the same
    sample the earlier benchmarks used; the policy is recorded either way so a
    later change of sampling cannot be mistaken for a change in the code.
    """
    tx_path = DATA_DIR / "train_transaction.csv"
    idn_path = DATA_DIR / "train_identity.csv"
    for path in (tx_path, idn_path):
        if not path.exists():
            raise SystemExit(
                f"missing {path}. The IEEE-CIS CSVs are not in the repo — download them "
                "from Kaggle into ml/data/ (see README)."
            )

    tx = pd.read_csv(tx_path, nrows=n_rows)
    idn = pd.read_csv(idn_path)
    df = tx.merge(idn, on="TransactionID", how="left")

    cols = {}
    for feat in FEATURES:
        s = df[feat] if feat in df.columns else pd.Series(np.nan, index=df.index)
        if feat in CATEGORICAL:
            m = encoders[feat]
            cols[feat] = s.map(lambda v, m=m: m.get("unknown" if pd.isna(v) else str(v),
                                                    m.get("unknown", 0)))
        else:
            cols[feat] = pd.to_numeric(s, errors="coerce").fillna(-999.0)
    X = pd.DataFrame(cols)[FEATURES].astype(np.float32).values
    tx_ids = df["TransactionID"].astype(np.int64).values

    provenance = {
        "source_files": {
            "train_transaction.csv": file_provenance(tx_path),
            "train_identity.csv": file_provenance(idn_path),
        },
        "selection": {"policy": "head", "rows_requested": n_rows, "rows_obtained": len(X)},
        "encoded_matrix": {
            "shape": list(X.shape),
            "dtype": str(X.dtype),
            # The hash of the matrix actually scored: proves a rerun consumed
            # identical inputs even if the CSVs or the encoders were replaced.
            "sha256": hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest(),
        },
        "tx_ids": {
            "first": int(tx_ids[0]),
            "last": int(tx_ids[-1]),
            "sha256": hashlib.sha256(tx_ids.tobytes()).hexdigest(),
        },
    }
    return X, tx_ids, provenance


# ── Harness ───────────────────────────────────────────────────────────────────
def make_run_id(tag: str | None, commit: str | None = None) -> str:
    """Timestamp, commit, random suffix, tag.

    The commit is in the directory name, not only in the manifest, so a listing
    of runs shows which code produced each one without opening anything. The
    random suffix keeps two runs started in the same second distinct.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if commit is None:
        commit = _sh("git", "rev-parse", "--short", "HEAD") or "nogit"
    parts = [stamp, commit, os.urandom(3).hex()]
    if tag:
        parts.append(tag)
    return "-".join(parts)


def claim_run_dir(run_dir: Path) -> Path:
    """Create a run directory, refusing to reuse one that already exists.

    Runs are immutable: a measurement is a historical fact about a machine at a
    moment, and overwriting one destroys the only evidence for whatever was
    published from it. Adding runs is the only way to change the record.
    """
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(
            f"{run_dir} already exists. Runs are never overwritten — only added. "
            "Drop --run-id to get a fresh one, or delete that directory deliberately "
            "if it holds a failed run."
        ) from None
    return run_dir


def seal_run(*paths: Path) -> None:
    """Make the recorded files read-only once the run is complete.

    Belt and braces alongside claim_run_dir: the directory name cannot be reused
    and the files inside cannot be edited in place, so a published number stays
    traceable to bytes that have not moved since.
    """
    for path in paths:
        if path.exists():
            path.chmod(0o444)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--transactions", "-n", type=int, default=100,
                   help="transactions timed per strategy per rep (default: 100)")
    p.add_argument("--reps", type=int, default=DEFAULT_REPS,
                   help="repetitions of the full strategy set, each with its own shuffled "
                        f"strategy order (default: {DEFAULT_REPS})")
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP,
                   help="warmup transactions per strategy per rep — a fixed count, not "
                        "reduced for strategies capped to fewer timed transactions. They "
                        "are measured and recorded like any other row, flagged "
                        f"warmup=true for the analysis step to exclude (default: "
                        f"{DEFAULT_WARMUP})")
    p.add_argument("--strategies", default=",".join(STRATEGIES),
                   help="comma-separated subset of strategies to run")
    p.add_argument("--kernel-transactions", type=int, default=DEFAULT_CAPS["kernel_200"],
                   help="cap for the kernel_* strategies, which cost tens of thousands of "
                        f"model evaluations per transaction (default: "
                        f"{DEFAULT_CAPS['kernel_200']})")
    p.add_argument("--order-seed", type=int, default=7,
                   help="seed for the per-rep strategy execution order (default: 7)")
    p.add_argument("--no-shuffle", action="store_true",
                   help="run strategies in declaration order instead of a seeded shuffle")
    p.add_argument("--subsample-seed", type=int, default=SUBSAMPLE_SEED,
                   help=f"seed for background sub-sampling (default: {SUBSAMPLE_SEED})")
    p.add_argument("--max-load", type=float, default=None,
                   help="1-minute load average above which the machine is not considered "
                        f"idle (default: {DEFAULT_MAX_LOAD_FRACTION} x logical CPUs)")
    p.add_argument("--allow-degraded", action="store_true",
                   help="run even if the measurement-condition checks fail (on battery, "
                        "low-power mode, throttled, or a busy machine). The failures and "
                        "the waiver are recorded in the manifest")
    p.add_argument("--conditions-note", default=None,
                   help="extra text appended to the manifest's measurement-conditions "
                        "note, e.g. how the machine was prepared")
    p.add_argument("--out", type=Path, default=RUNS_DIR,
                   help="directory to create the run under (default: docs/benchmark_runs)")
    p.add_argument("--run-id", default=None, help="override the generated run id")
    p.add_argument("--tag", default=None, help="label appended to the run id, e.g. smoke")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    unknown = [s for s in strategies if s not in STRATEGIES]
    if unknown:
        raise SystemExit(f"unknown strategies: {unknown}. Known: {STRATEGIES}")

    run_id = args.run_id or make_run_id(args.tag)
    run_dir = Path(args.out).resolve() / run_id
    manifest_path = run_dir / "manifest.json"
    records_path = run_dir / "records.parquet"

    caps = {
        name: min(args.transactions,
                  args.kernel_transactions if name in KERNEL_STRATEGIES else args.transactions)
        for name in strategies
    }

    environment = environment_provenance()
    print(f"Run {run_id}")
    print(f"  commit {environment['git']['commit_short']}"
          f"{' (DIRTY TREE)' if environment['git']['dirty'] else ''}, "
          f"python {environment['runtime']['python']}, shap {environment['libraries']['shap']}, "
          f"{environment['hardware']['machine']} / "
          f"{environment['hardware']['cpu_count_logical']} cpus")
    print(f"  output {run_dir}")

    # ── Measurement conditions preflight ─────────────────────────────────────
    cpu_count = environment["hardware"]["cpu_count_logical"]
    max_load = args.max_load if args.max_load is not None else round(
        DEFAULT_MAX_LOAD_FRACTION * (cpu_count or 4), 2)
    conditions = check_conditions(environment["power_at_start"],
                                  environment["load_average_at_start"], cpu_count, max_load)
    if args.conditions_note:
        conditions["note"] += f" Operator note: {args.conditions_note}"
    conditions["waived"] = bool(conditions["failed"]) and args.allow_degraded
    for name, check in conditions["checks"].items():
        print(f"  {'ok  ' if check['passed'] else 'FAIL'} {name}: {check['observed']}")
    if conditions["failed"] and not args.allow_degraded:
        raise SystemExit(
            f"measurement conditions not met: {', '.join(conditions['failed'])}.\n"
            "Latency measured under these conditions is not comparable to a run taken "
            "without them. Fix the machine state, or pass --allow-degraded to record a "
            "run that says so in its manifest."
        )
    if conditions["waived"]:
        print(f"  WAIVED: {', '.join(conditions['failed'])} (--allow-degraded)")

    # Claimed only once the run is going ahead, so a refused preflight does not
    # litter the runs directory with empty measurement-free directories.
    claim_run_dir(run_dir)

    # ── Artifacts ────────────────────────────────────────────────────────────
    print("Loading v3 model + artifacts...")
    onnx_path = MODELS_DIR / "txwatch_v3.onnx"
    lgbm_path = MODELS_DIR / "txwatch_v3_lgbm.pkl"
    encoders_path = MODELS_DIR / "encoders_v3.pkl"
    background_path = MODELS_DIR / "background_v3.npy"

    session = rt.InferenceSession(str(onnx_path))
    input_name = session.get_inputs()[0].name
    with open(lgbm_path, "rb") as f:
        lgbm_model = pickle.load(f)
    background = np.load(background_path)
    with open(encoders_path, "rb") as f:
        encoders = pickle.load(f)

    def predict_fn(X):
        preds = session.run(None, {input_name: X.astype(np.float32)})
        return np.array([p[1] for p in preds[1]])

    print("Loading + encoding transactions...")
    X, tx_ids, dataset = load_transactions(args.transactions, encoders)
    print(f"  matrix {X.shape}")

    # ── Build every strategy once ────────────────────────────────────────────
    # Built up front rather than per rep, so explainer construction cost is
    # recorded once and never lands inside a timed transaction.
    built, strategy_meta = {}, {}
    for name in strategies:
        t0 = time.perf_counter_ns()
        built[name] = load_strategy(name, model=lgbm_model, background_data=background,
                                    predict_fn=predict_fn, seed=args.subsample_seed)
        init_ns = time.perf_counter_ns() - t0
        strategy_meta[name] = {**built[name].config(), "init_ns": init_ns,
                               "transactions_per_rep": caps[name]}

    # Every strategy must attribute the same space, or differencing their
    # attributions is meaningless. Checked here rather than trusted, because the
    # failure is silent: probability-space and log-odds attributions are both
    # plausible-looking numbers of the same shape.
    spaces = {name: meta["output_space"] for name, meta in strategy_meta.items()}
    if len(set(spaces.values())) > 1:
        raise SystemExit(f"strategies disagree on output space: {spaces}. "
                         "Their SHAP values are not comparable.")
    output_space = next(iter(spaces.values()))
    print(f"\nAll {len(strategies)} strategies attribute: {output_space}")

    # ── Execution order ──────────────────────────────────────────────────────
    order = build_execution_order(strategies, args.reps, args.order_seed,
                                  shuffle=not args.no_shuffle)

    clock = {
        "note": "all *_ns record fields except wall_start_ns are time.perf_counter_ns "
                "(monotonic, same process); the origins below tie them to wall time",
        "perf_counter_ns_at_start": time.perf_counter_ns(),
        "monotonic_ns_at_start": time.monotonic_ns(),
        "wall_time_ns_at_start": time.time_ns(),
        "perf_counter_resolution_s": time.get_clock_info("perf_counter").resolution,
        "perf_counter_monotonic": time.get_clock_info("perf_counter").monotonic,
    }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        # Which experiment produced this run, and so which record columns carry
        # data. scripts/measure_async_lag.py writes "async_lag" runs in the same
        # format, read by the same analysis script.
        "run_kind": "strategy_latency",
        "tag": args.tag,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "finished_at": None,
        "invocation": {
            "script": str(Path(__file__).resolve().relative_to(REPO_ROOT)),
            "argv": sys.argv[1:] if argv is None else list(argv),
            "cwd": str(Path.cwd()),
        },
        "config": {
            "model_version": "v3",
            "features": FEATURES,
            "n_features": len(FEATURES),
            "strategies": strategies,
            # The space every strategy in this run attributes. Stated at the run
            # level as well as per strategy because it belongs in the methods
            # section: these are log-odds attributions, so their magnitudes are
            # not probability changes and an MAE in these units is not an error
            # in risk score.
            "output_space": output_space,
            "reps": args.reps,
            "warmup_per_block": args.warmup,
            "transactions_per_block": caps,
            "shuffle_strategy_order": not args.no_shuffle,
            "order_seed": args.order_seed,
            "subsample_seed": args.subsample_seed,
            # The realised order, not just the seed: reproducing it must not
            # depend on this machine's shuffle implementation.
            "execution_order": {str(rep): names for rep, names in enumerate(order)},
        },
        "clock": clock,
        "measurement_conditions": conditions,
        "strategies": strategy_meta,
        # One entry per (rep, strategy) block, appended as the run proceeds:
        # when it started, how long it took, and what the machine's load and
        # thermal state were at its boundaries.
        "blocks": [],
        "dataset": dataset,
        "artifacts": {
            "txwatch_v3.onnx": file_provenance(onnx_path),
            "txwatch_v3_lgbm.pkl": file_provenance(lgbm_path),
            "encoders_v3.pkl": file_provenance(encoders_path),
            # Not tracked in git (contains real IEEE-CIS rows); the hash proves a
            # regenerated copy is identical to the one measured here.
            "background_v3.npy": file_provenance(background_path),
        },
        "environment": environment,
        "records": {
            "path": records_path.name,
            "format": "parquet",
            "columns": [f.name for f in RECORD_SCHEMA],
            "rows": None,
            "sha256": None,
        },
        "counts": {"records_written": 0, "errors": 0},
    }
    # Written before any timing so a crashed or killed run still leaves a
    # manifest describing what it was doing.
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    # ── Run ──────────────────────────────────────────────────────────────────
    n_features = len(FEATURES)
    order_index = 0
    block_index = 0
    rows_written = 0
    errors = 0

    writer = pq.ParquetWriter(records_path, RECORD_SCHEMA)
    try:
        for rep, names in enumerate(order):
            for name in names:
                strategy = built[name]
                n = caps[name]
                sequence = block_sequence(args.warmup, n)
                n_warmup = sum(1 for _, is_warmup in sequence if is_warmup)
                print(f"\n[rep {rep}] block {block_index}: {name}, "
                      f"{n_warmup} warmup + {n} timed")

                block_wall_start = time.time_ns()
                block_start = time.perf_counter_ns()
                block_load_start = load_average()
                first_order_index = order_index

                batch = {field.name: [] for field in RECORD_SCHEMA}
                for within, (tx_row, is_warmup) in enumerate(sequence):
                    row = X[tx_row:tx_row + 1]

                    wall_start = time.time_ns()
                    infer_start = time.perf_counter_ns()
                    score = float(predict_fn(row)[0])
                    infer_end = time.perf_counter_ns()

                    values, reported_ms, error = None, None, None
                    shap_start = time.perf_counter_ns()
                    try:
                        raw_values, reported_ms = strategy.compute(row)
                        values = [float(raw_values[str(i)]) for i in range(n_features)]
                    except Exception as exc:  # recorded, not fatal: one bad row
                        error = f"{type(exc).__name__}: {exc}"  # must not lose the rest
                        errors += 1
                    shap_end = time.perf_counter_ns()

                    batch["run_id"].append(run_id)
                    batch["rep"].append(rep)
                    batch["strategy"].append(name)
                    batch["order_index"].append(order_index)
                    batch["block_index"].append(block_index)
                    batch["within_block_index"].append(within)
                    batch["warmup"].append(is_warmup)
                    batch["tx_id"].append(int(tx_ids[tx_row]))
                    batch["tx_row"].append(tx_row)
                    batch["wall_start_ns"].append(wall_start)
                    batch["infer_start_ns"].append(infer_start)
                    batch["infer_end_ns"].append(infer_end)
                    batch["shap_start_ns"].append(shap_start)
                    batch["shap_end_ns"].append(shap_end)
                    batch["infer_ns"].append(infer_end - infer_start)
                    batch["shap_ns"].append(shap_end - shap_start)
                    batch["strategy_reported_ms"].append(
                        float(reported_ms) if reported_ms is not None else None)
                    batch["score"].append(score)
                    batch["shap_values"].append(values)
                    batch["error"].append(error)
                    # Nothing is deferred here: this harness computes SHAP inline
                    # and measures it directly. Those columns belong to
                    # scripts/measure_async_lag.py.
                    for column in DEFERRED_COLUMNS:
                        batch[column].append(None)
                    order_index += 1

                # Caught here rather than by pyarrow's column-length error, which
                # names a column but not the reason: a schema column nobody fills
                # is a measurement silently missing from every run.
                lengths = {name: len(values) for name, values in batch.items()}
                if len(set(lengths.values())) != 1:
                    raise SystemExit(
                        "record columns have inconsistent lengths, so a schema column is "
                        f"not being filled: {lengths}"
                    )
                # One row group per block, so a long run leaves a readable file
                # even if it is interrupted part way through.
                writer.write_table(pa.table(batch, schema=RECORD_SCHEMA))
                block_end = time.perf_counter_ns()
                rows_written += len(sequence)

                manifest["blocks"].append({
                    "block_index": block_index,
                    "rep": rep,
                    "strategy": name,
                    "position_in_rep": names.index(name),
                    "warmup": n_warmup,
                    "timed": n,
                    "order_index_range": [first_order_index, order_index - 1],
                    "wall_start": datetime.fromtimestamp(
                        block_wall_start / 1e9, timezone.utc).isoformat(timespec="milliseconds"),
                    "wall_start_ns": block_wall_start,
                    "perf_start_ns": block_start,
                    "perf_end_ns": block_end,
                    "duration_ns": block_end - block_start,
                    "load_average_at_start": block_load_start,
                    "load_average_at_end": load_average(),
                    # Sampled per block: a throttle that begins mid-run is
                    # visible as the block where this flips.
                    "thermal_at_end": thermal_state(),
                })
                block_index += 1
                # Rewritten every block, so an interrupted run still carries the
                # timing of the blocks that did complete.
                manifest["counts"] = {"records_written": rows_written, "errors": errors,
                                      "blocks": block_index}
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                print(f"  {len(sequence)} records in "
                      f"{(block_end - block_start) / 1e9:.1f}s ({rows_written} total)")
    finally:
        writer.close()

    # ── Close out the manifest ───────────────────────────────────────────────
    manifest["status"] = "complete" if errors == 0 else "complete_with_errors"
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["clock"]["perf_counter_ns_at_end"] = time.perf_counter_ns()
    manifest["clock"]["wall_time_ns_at_end"] = time.time_ns()
    manifest["environment"]["power_at_end"] = power_state()
    manifest["environment"]["load_average_at_end"] = load_average()
    manifest["records"]["rows"] = rows_written
    manifest["records"]["bytes"] = records_path.stat().st_size
    manifest["records"]["sha256"] = sha256_file(records_path)
    manifest["counts"] = {"records_written": rows_written, "errors": errors,
                          "blocks": block_index}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    seal_run(records_path, manifest_path)

    print(f"\n{rows_written} records, {errors} errors → {run_dir}")
    print("Run sealed read-only; add new runs rather than editing this one.")
    print(f"Analyse with: python analyze_benchmark.py {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
