"""
Build the manuscript's tables and figure inputs from recorded benchmark runs.

benchmark.py measures and records; analyze_benchmark.py loads and checks. This
script is the last step: it turns one or more recorded runs into the exact
tables and figure data the write-up quotes, so no number in the manuscript is
ever typed by hand. It recomputes no measurement — every latency comes from a
`shap_ns` already in a Parquet file and every attribution from a `shap_values`
already recorded there.

What it emits into results/ (regenerable, gitignored):

    latency.md      per-strategy p50/p95/p99 with bootstrap confidence intervals
    stability.md    the same p50/p95 computed within each rep separately
    fidelity.md     per-strategy error against exact TreeSHAP, or why it refused
    inventory.md    what was read and what was dropped before aggregating
    summary.json    every number above plus the provenance to reproduce it
    *.csv           tidy figure data (see the note on plotting below)

Three deliberate choices worth knowing before reading the output:

- **Warmup and error rows are dropped, and the drop is reported.** The harness
  flags warmup rather than discarding it, which is only worth anything if the
  exclusion is visible downstream; inventory.md is where it becomes visible.
- **Fidelity is gated on output space.** A run whose strategies do not declare
  the space they attribute predates output-space alignment, when KernelSHAP
  explained probability while the tree strategies explained log-odds. Its
  fidelity metrics would be arithmetic on incompatible units, so this script
  refuses to emit them rather than printing a plausible-looking number.
- **Per-rep spread instead of a cluster bootstrap.** Five reps are too few for a
  cluster bootstrap to say anything useful, but the question a reader actually
  has — "was one rep thermally favoured?" — is answered directly by showing each
  rep's own percentiles next to that block's timestamp and load average.

Figures are emitted as data, not images: matplotlib is not a dependency of this
repo and adding one is the user's call. The CSVs are shaped for a plotting tool
to read directly.

    python analysis/build_results.py                       # all strategy_latency runs
    python analysis/build_results.py docs/benchmark_runs/<run_id> ...
    python analysis/build_results.py --smoke                # CI-sized self-check
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parent
SERVICE_DIR = REPO_ROOT / "services" / "inference"
RUNS_DIR = REPO_ROOT / "docs" / "benchmark_runs"
DEFAULT_OUT = REPO_ROOT / "results"

# The service modules are flat (analyze_benchmark.py does `import fidelity`), so
# the service directory has to be importable. Same insert the service's own
# conftest.py does, for the same reason.
sys.path.insert(0, str(SERVICE_DIR))

import analyze_benchmark  # noqa: E402  (import follows the sys.path insert above)
import fidelity  # noqa: E402
from exact_cache import ExactShapCache  # noqa: E402

# Runs written by benchmark.py before `run_kind` existed carry no such key, and
# they are strategy-latency runs — the same default analyze_benchmark.py applies.
DEFAULT_RUN_KIND = "strategy_latency"

# Smoke mode trades interval width for wall time: enough resamples to prove the
# bootstrap path runs and is seeded, far too few to quote.
SMOKE_RESAMPLES = 200
SMOKE_DESIGN = {
    "strategies": ("exact_tree", "reduced_tree_50", "feature_sampled", "kernel_200"),
    "reps": 3,
    "warmup": 2,
    "timed": 8,
    "n_features": 6,
}

# The per-transaction metrics fidelity.compare() returns, in the order the
# tables present them, with the digits each one is worth quoting to.
# MAE is last and labelled: its units are log-odds (see fidelity.py), so an MAE
# of 0.017 is not "1.7% wrong" and must never be read as one.
# The labels carry no "|" character: these become Markdown table headers, where
# a pipe would split the cell.
FIDELITY_FIELDS = (
    ("relative_mae", "relative MAE", 4),
    ("top5_overlap", "top-5 overlap", 3),
    ("spearman_abs", "Spearman rho (magnitudes)", 3),
    ("sign_agreement", "sign agreement", 3),
    ("mae", "MAE (log-odds)", 5),
)

# Columns the analysis reads. Only these: the deferred-explanation columns are
# null in a strategy-latency run and absent altogether from files written before
# they were added, so selecting them would make this script refuse older runs it
# can perfectly well aggregate.
NEEDED_COLUMNS = ("run_id", "strategy", "rep", "warmup", "error", "tx_id",
                  "shap_ns", "shap_values")


# ── Provenance ────────────────────────────────────────────────────────────────
def rel_to_repo(path: Path) -> str:
    """Repo-relative where possible, absolute otherwise.

    Paths recorded in the output should be quotable in the manuscript, which
    means repo-relative — but --out, --cache and a test's tmp_path can all sit
    outside the repo, and a provenance field is no place to raise.
    """
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def git_commit() -> dict:
    """The commit this analysis ran at — which is not the commit that measured.

    Read with subprocess rather than benchmark.environment_provenance(), which
    would be the obvious reuse: importing benchmark pulls in onnxruntime, shap
    and pandas, and this script deliberately needs nothing but numpy and pyarrow
    so it can run in a small environment (see analysis/requirements.txt). The
    commit that produced each measurement is read from that run's own manifest
    instead, and that is the one the numbers are attributable to.
    """
    def sh(*cmd) -> str | None:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10,
                                 check=True, cwd=REPO_ROOT)
            return out.stdout.strip() or None
        except (subprocess.SubprocessError, OSError):
            return None

    return {
        "commit": sh("git", "rev-parse", "HEAD"),
        "commit_short": sh("git", "rev-parse", "--short", "HEAD"),
        "dirty": bool(sh("git", "status", "--porcelain")),
    }


# ── Run discovery and loading ─────────────────────────────────────────────────
COMPLETE_STATUSES = ("complete", "complete_with_errors")


def discover_runs(runs_dir: Path,
                  kind: str = DEFAULT_RUN_KIND) -> tuple[list[Path], list[tuple[str, str]]]:
    """Run directories of the requested kind, oldest first, plus what was skipped.

    Ordered by run id, which is a UTC timestamp prefix, so the ordering is the
    order the runs were recorded rather than whatever the filesystem returns.

    A run still in progress is skipped rather than failed on: the harness writes
    its manifest before the first measurement and rewrites it after every block,
    so a directory whose status is "running" is a benchmark happening right now,
    with a Parquet file that has no footer yet. Passing such a directory on the
    command line still fails loudly — that is an explicit request for a run that
    cannot be aggregated — but discovery must not break because someone is
    recording in the next terminal.
    """
    found, skipped = [], []
    for manifest_path in sorted(runs_dir.glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            skipped.append((manifest_path.parent.name, f"unreadable manifest: {exc}"))
            continue
        if manifest.get("run_kind", DEFAULT_RUN_KIND) != kind:
            continue
        status = manifest.get("status")
        if status not in COMPLETE_STATUSES:
            skipped.append((manifest.get("run_id", manifest_path.parent.name),
                            f"status is {status!r}, not complete"))
            continue
        found.append(manifest_path.parent)
    return found, skipped


def load_runs(run_dirs: list[Path]) -> tuple[list[dict], list[str]]:
    """Load every run and cross-check each against its own manifest.

    Returns (runs, problems). A problem is never worked around here: a manifest
    that disagrees with its records means one of the two was edited, truncated
    or swapped, and aggregating either of them would launder that into the
    manuscript.
    """
    runs, problems = [], []
    for run_dir in run_dirs:
        try:
            manifest, table = analyze_benchmark.load_run(run_dir)
        except (OSError, pa.ArrowInvalid) as exc:
            # A truncated or footerless Parquet file — most often a run that is
            # still being written. Reported as a problem, not raised, so every
            # selected run gets checked before anything stops.
            problems.append(f"{run_dir.name}: cannot read the records: {exc}")
            continue
        for problem in analyze_benchmark.check(manifest, table, run_dir):
            problems.append(f"{manifest['run_id']}: {problem}")
        runs.append({
            "run_dir": run_dir,
            "run_id": manifest["run_id"],
            "manifest": manifest,
            "table": table,
        })
    return runs, problems


def run_provenance(run: dict) -> dict:
    """What a reader needs to tie one table back to one measurement."""
    manifest = run["manifest"]
    env = manifest.get("environment") or {}
    conditions = manifest.get("measurement_conditions") or {}
    records = manifest.get("records") or {}
    return {
        "run_id": run["run_id"],
        "run_dir": rel_to_repo(run["run_dir"]),
        "run_kind": manifest.get("run_kind", DEFAULT_RUN_KIND),
        "status": manifest.get("status"),
        "started_at": manifest.get("started_at"),
        "finished_at": manifest.get("finished_at"),
        "commit": (env.get("git") or {}).get("commit"),
        "commit_short": (env.get("git") or {}).get("commit_short"),
        "dirty_tree": (env.get("git") or {}).get("dirty"),
        "machine": (env.get("hardware") or {}).get("machine"),
        "cpu_brand": (env.get("hardware") or {}).get("cpu_brand"),
        "shap_version": (env.get("libraries") or {}).get("shap"),
        "output_space": (manifest.get("config") or {}).get("output_space"),
        "reps": (manifest.get("config") or {}).get("reps"),
        "warmup_per_block": (manifest.get("config") or {}).get("warmup_per_block"),
        "n_features": (manifest.get("config") or {}).get("n_features"),
        "conditions_all_passed": conditions.get("all_passed"),
        "conditions_failed": conditions.get("failed") or [],
        "conditions_waived": conditions.get("waived"),
        "throttled_blocks": [b["block_index"] for b in
                             analyze_benchmark.throttled_blocks(manifest)],
        # The digest of the bytes actually read, recomputed here rather than
        # copied from the manifest: load_runs() has already compared the two, so
        # this records what was aggregated, not what was claimed.
        "records_sha256": records.get("sha256"),
        "records_rows": run["table"].num_rows,
    }


# ── Warmup and error exclusion ────────────────────────────────────────────────
def partition_records(table, run_id: str) -> tuple[list[dict], dict]:
    """Split one run's records into the measured set and the dropped ones.

    Returns (measured, counts). Warmup is checked before error so a row that is
    both is reported once, under warmup: it was never going to be measured, and
    counting it as an error would overstate how often a strategy failed.

    A measured row keeps its `shap_values` even when the vector is null, which
    only happens if a strategy returned nothing without raising; those rows are
    counted separately and drop out of fidelity but not out of latency, because
    the timing was still a real timing.

    This applies the same exclusion analyze_benchmark.measured_column() does,
    but row-wise rather than column-wise: fidelity has to join a row's timing to
    that same row's attribution vector and tx_id, and the drop counts have to be
    reportable, neither of which survives extracting one column at a time.
    """
    missing = [c for c in NEEDED_COLUMNS if c not in table.column_names]
    if missing:
        raise SystemExit(f"{run_id}: records are missing columns {missing} — this is not "
                         "a strategy-latency run in the current record schema")

    measured, counts = [], {}
    for row in table.select(list(NEEDED_COLUMNS)).to_pylist():
        entry = counts.setdefault(row["strategy"], {
            "records": 0, "warmup": 0, "errors": 0, "missing_timing": 0,
            "no_shap_values": 0, "measured": 0,
        })
        entry["records"] += 1
        if row["warmup"]:
            entry["warmup"] += 1
            continue
        if row["error"]:
            entry["errors"] += 1
            continue
        if row["shap_ns"] is None:
            entry["missing_timing"] += 1
            continue
        if row["shap_values"] is None:
            entry["no_shap_values"] += 1
        entry["measured"] += 1
        row["run_id"] = run_id
        measured.append(row)
    return measured, counts


def total_counts(per_run: dict[str, dict]) -> dict:
    keys = ("records", "warmup", "errors", "missing_timing", "no_shap_values", "measured")
    totals = {key: 0 for key in keys}
    for counts in per_run.values():
        for entry in counts.values():
            for key in keys:
                totals[key] += entry[key]
    return totals


# ── Intervals ─────────────────────────────────────────────────────────────────
def mean_ci(values, resamples: int, seed: int, level: float) -> dict | None:
    """A mean and a percentile-bootstrap confidence interval for it.

    The percentile intervals in this script all come from
    analyze_benchmark.percentile_ci, which resamples a percentile. A mean is a
    different statistic and cannot be obtained from it, so this is its sibling:
    same resampling scheme, same seed and resample count, same return shape, so
    a mean interval and a median interval in the same table are drawn the same
    way and are directly comparable.
    """
    sample = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if sample.size == 0:
        return None

    point = float(sample.mean())
    if sample.size == 1:
        return {"n": 1, "statistic": "mean", "value": point, "ci_low": None,
                "ci_high": None, "ci_level": level, "resamples": 0, "seed": seed}

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, sample.size, size=(resamples, sample.size))
    stats = sample[draws].mean(axis=1)
    tail = (1.0 - level) / 2.0
    return {
        "n": int(sample.size),
        "statistic": "mean",
        "value": point,
        "ci_low": float(np.percentile(stats, tail * 100)),
        "ci_high": float(np.percentile(stats, (1.0 - tail) * 100)),
        "ci_level": level,
        "resamples": resamples,
        "seed": seed,
    }


# ── Latency ───────────────────────────────────────────────────────────────────
def latency_table(measured: list[dict], resamples: int, seed: int, level: float) -> dict:
    """Per-strategy SHAP latency percentiles with bootstrap intervals.

    Measurements are pooled across reps (and across runs, if more than one was
    selected) before resampling: the percentile being estimated is a property of
    the strategy, not of any one rep, and pooling is what gives the tail enough
    observations to bound. Whether the reps agreed well enough for that pooling
    to be fair is the question stability_table() answers.
    """
    by_strategy: dict[str, list[float]] = {}
    run_ids: dict[str, set[str]] = {}
    for row in measured:
        by_strategy.setdefault(row["strategy"], []).append(row["shap_ns"] / 1e6)  # ns → ms
        run_ids.setdefault(row["strategy"], set()).add(row["run_id"])

    table = {}
    for name, values in by_strategy.items():
        entry = {"strategy": name, "n": len(values), "runs": sorted(run_ids[name])}
        for q in (50, 95, 99):
            entry[f"p{q}_ms"] = analyze_benchmark.percentile_ci(values, q, resamples, seed,
                                                                level)
        entry["min_ms"] = min(values)
        entry["max_ms"] = max(values)
        table[name] = entry

    # Speedup against exact TreeSHAP at the median, because "18x faster than
    # exact" is the claim the manuscript makes and it should not be arithmetic
    # someone does in their head from two other columns.
    baseline = table.get("exact_tree", {}).get("p50_ms")
    for entry in table.values():
        entry["speedup_vs_exact_p50"] = (
            baseline["value"] / entry["p50_ms"]["value"]
            if baseline and entry["p50_ms"] and entry["p50_ms"]["value"] > 0 else None
        )
    return table


def strategy_order(latency: dict) -> list[str]:
    """Strategies fastest first — one order shared by every table.

    Latency order rather than alphabetical so the latency and fidelity tables
    can be read side by side as a trade-off, row for row.
    """
    return sorted(latency, key=lambda name: (latency[name]["p50_ms"] or {}).get("value", 0.0))


# ── Per-rep stability ─────────────────────────────────────────────────────────
def block_index_by_key(runs: list[dict]) -> dict[tuple[str, int, str], dict]:
    """(run_id, rep, strategy) → that block's manifest entry."""
    index = {}
    for run in runs:
        for block in run["manifest"].get("blocks") or []:
            index[(run["run_id"], block["rep"], block["strategy"])] = block
    return index


def stability_table(measured: list[dict], runs: list[dict]) -> list[dict]:
    """Each strategy's p50 and p95 computed inside each rep on its own.

    Point estimates only, deliberately. A bootstrap interval per rep would be an
    interval on ~100 observations of a quantity we are only using to compare
    reps against each other, and reporting five intervals invites reading them as
    five independent results. The reader's actual question is whether one rep ran
    hotter or busier than the others, so each row carries that block's wall-clock
    start, its load average and its thermal sample from the manifest.
    """
    grouped: dict[tuple[str, str, int], list[float]] = {}
    for row in measured:
        key = (row["strategy"], row["run_id"], row["rep"])
        grouped.setdefault(key, []).append(row["shap_ns"] / 1e6)

    blocks = block_index_by_key(runs)
    rows = []
    for (strategy, run_id, rep), values in sorted(grouped.items()):
        block = blocks.get((run_id, rep, strategy)) or {}
        load = block.get("load_average_at_start") or [None]
        rows.append({
            "strategy": strategy,
            "run_id": run_id,
            "rep": rep,
            "n": len(values),
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "block_index": block.get("block_index"),
            "position_in_rep": block.get("position_in_rep"),
            "wall_start": block.get("wall_start"),
            "load_average_1m": load[0],
            "throttled": (block.get("thermal_at_end") or {}).get("throttled"),
        })
    return rows


def stability_spread(rows: list[dict]) -> dict:
    """How far apart the reps landed, per strategy.

    The ratio is the headline: a strategy whose slowest rep is 1.05x its fastest
    is stable across reps, and one at 1.6x is telling you the pooled percentile
    above is averaging over two different machine states.
    """
    spread = {}
    for row in rows:
        entry = spread.setdefault(row["strategy"], {"strategy": row["strategy"], "reps": 0,
                                                    "p50_values": []})
        entry["reps"] += 1
        entry["p50_values"].append(row["p50_ms"])
    for entry in spread.values():
        values = entry.pop("p50_values")
        entry["p50_min_ms"] = min(values)
        entry["p50_max_ms"] = max(values)
        entry["p50_median_ms"] = float(np.percentile(values, 50))
        entry["p50_max_over_min"] = (max(values) / min(values)) if min(values) > 0 else None
    return spread


# ── Fidelity ──────────────────────────────────────────────────────────────────
def fidelity_records(runs: list[dict], measured: list[dict],
                     cache_path: Path) -> tuple[list[dict], list[dict], dict]:
    """Per-transaction fidelity against exact TreeSHAP, joined on tx_id.

    Returns (records, refusals, meta). Ground truth comes from the run's own
    `exact_tree` rows through ExactShapCache, so nothing is recomputed and the
    comparison is against a vector produced by the same process, the same model
    and the same conditions as the approximation it is being compared to.

    A run is refused outright — no metrics at all — if its strategies do not all
    declare one output space. That is fidelity.check_same_space()'s job and its
    verdict is final here: log-odds attributions differenced against probability
    ones give a plausible number that means nothing.
    """
    refusals: list[dict] = []
    # Grouped by (model hash, output space) because that pair *is* the definition
    # of ground truth. Two runs against different models have different exact
    # values, and pooling their errors into one row would average two
    # incomparable quantities.
    caches: dict[tuple[str, str], ExactShapCache] = {}
    spaces: dict[str, str] = {}
    keyed: dict[str, tuple[str, str]] = {}
    added_from = {}

    for run in runs:
        manifest = run["manifest"]
        try:
            space = fidelity.check_same_space(manifest)
        except ValueError as exc:
            refusals.append({"run_id": run["run_id"], "reason": str(exc)})
            continue
        artifacts = manifest.get("artifacts") or {}
        model_sha = (artifacts.get("txwatch_v3_lgbm.pkl") or {}).get("sha256")
        if not model_sha:
            refusals.append({
                "run_id": run["run_id"],
                "reason": "manifest records no SHA-256 for the LightGBM artifact, so the "
                          "ground truth these attributions came from cannot be identified",
            })
            continue
        key = (model_sha, space)
        cache = caches.get(key)
        if cache is None:
            cache = caches[key] = ExactShapCache(cache_path, model_sha, space)
        added_from[run["run_id"]] = cache.update_from_records(run["table"], run["run_id"])
        spaces[run["run_id"]] = space
        keyed[run["run_id"]] = key

    def describe(caches, added, unmatched) -> dict:
        """One meta shape for every exit from this function."""
        key = next(iter(caches), (None, None))
        return {
            "caches": len(caches),
            "model_sha256": key[0],
            "output_space": key[1],
            "ground_truth_transactions": len(next(iter(caches.values()))) if caches else 0,
            "cache_entries_added_per_run": added,
            "unmatched_transactions": unmatched,
            "cache_path": rel_to_repo(cache_path) if caches else None,
        }

    if len(caches) > 1:
        # Refuse rather than silently pick one: the tables downstream have one
        # row per strategy, with nowhere to say "against which ground truth".
        return [], refusals + [{
            "run_id": ", ".join(spaces),
            "reason": f"the selected runs span {len(caches)} distinct (model, output space) "
                      "pairs, which are different ground truths. Analyse them separately.",
        }], describe({}, added_from, {})

    records, unmatched = [], {}
    for row in measured:
        key = keyed.get(row["run_id"])
        if key is None or row["shap_values"] is None:
            continue
        exact = caches[key].get(row["tx_id"])
        if exact is None:
            # No exact vector for this transaction in this run: the strategy's
            # cap let it reach a row exact_tree never explained. Counted, not
            # filled in, because computing one here would be a new measurement.
            unmatched[row["strategy"]] = unmatched.get(row["strategy"], 0) + 1
            continue
        try:
            metrics = fidelity.compare(row["shap_values"], exact)
        except ValueError as exc:
            # A width mismatch between an approximation and its ground truth is
            # corruption, not a fidelity result. Stop rather than skip the row.
            raise SystemExit(f"{row['run_id']} {row['strategy']} tx {row['tx_id']}: "
                             f"{exc}") from exc
        records.append({"strategy": row["strategy"], "run_id": row["run_id"],
                        "rep": row["rep"], "tx_id": row["tx_id"], **metrics})

    if caches:
        # Saved so a later analysis of a different run against the same model
        # can reuse the ground truth instead of needing that run to have
        # measured exact TreeSHAP itself.
        next(iter(caches.values())).save()
    return records, refusals, describe(caches, added_from, unmatched)


def aggregate_metric(values, resamples: int, seed: int, level: float) -> dict:
    """Mean and median of one per-transaction metric, each with a bootstrap CI.

    Both are reported because they answer different questions: the mean is what
    a "typical error" claim implies, the median is what survives the handful of
    transactions whose exact attributions are tiny and whose relative error is
    therefore huge. `n_undefined` counts the transactions where the metric does
    not exist at all (fidelity.py returns None rather than a misleading zero),
    and those are excluded from both.
    """
    clean = [v for v in values if v is not None]
    return {
        "n": len(clean),
        "n_undefined": len(values) - len(clean),
        "mean": mean_ci(clean, resamples, seed, level),
        "median": analyze_benchmark.percentile_ci(clean, 50, resamples, seed, level),
    }


def collapse_to_transactions(rows: list[dict]) -> list[dict]:
    """One value per (run, transaction), averaging over reps.

    Fidelity is a property of a transaction, not of a measurement occasion. Every
    strategy here is deterministic — seeded backgrounds, and KernelSHAP seeds its
    coalition draw around each call — so the five reps of a five-rep run produce
    bit-identical attributions and therefore five identical copies of each
    metric. Bootstrapping over those copies as if they were independent
    observations shrinks the interval by about sqrt(reps): the 500 rows of a
    5x100 run carry 100 transactions' worth of information, not 500.

    Averaging per transaction first makes the bootstrap resample transactions,
    which is the unit that actually varies. It is also the right thing if a
    strategy ever becomes non-deterministic, since then the per-rep spread within
    a transaction is measurement noise that belongs inside the cluster rather
    than inflating n.
    """
    grouped: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["run_id"], row["tx_id"]), []).append(row)

    collapsed = []
    for (run_id, tx_id), group in grouped.items():
        entry = {"run_id": run_id, "tx_id": tx_id, "reps": len(group),
                 "strategy": group[0]["strategy"]}
        for field, _, _ in FIDELITY_FIELDS:
            values = [row[field] for row in group if row.get(field) is not None]
            # None where the metric is undefined for this transaction, so
            # aggregate_metric counts it as undefined rather than dropping it
            # silently or averaging it as zero.
            entry[field] = (sum(values) / len(values)) if values else None
        collapsed.append(entry)
    return collapsed


def fidelity_table(records: list[dict], resamples: int, seed: int, level: float) -> dict:
    """Per-strategy aggregates of the per-transaction fidelity metrics."""
    by_strategy: dict[str, list[dict]] = {}
    for record in records:
        by_strategy.setdefault(record["strategy"], []).append(record)

    table = {}
    for name, rows in by_strategy.items():
        # Aggregated over transactions, not over comparisons: see
        # collapse_to_transactions for why the difference matters to the
        # intervals. Both counts are reported so the n behind an interval is
        # never mistaken for the number of measurements taken.
        per_transaction = collapse_to_transactions(rows)
        entry = {"strategy": name, "comparisons": len(rows),
                 "transactions": len(per_transaction),
                 "reps_per_transaction": sorted({row["reps"] for row in per_transaction}),
                 "metrics": {
                     field: aggregate_metric([row.get(field) for row in per_transaction],
                                             resamples, seed, level)
                     for field, _, _ in FIDELITY_FIELDS
                 }}
        table[name] = entry
    return table


# ── Rendering ─────────────────────────────────────────────────────────────────
def render_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """A GitHub-flavoured Markdown table, numeric columns right-aligned."""
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---" if i == 0 else "---:"
                                 for i in range(len(headers))]) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def fmt_ci(entry: dict | None, digits: int = 3) -> str:
    """A point estimate with its interval, or an honest blank."""
    if entry is None:
        return "—"
    if entry.get("ci_low") is None:
        return f"{entry['value']:.{digits}f} (n=1, no interval)"
    return (f"{entry['value']:.{digits}f} "
            f"[{entry['ci_low']:.{digits}f}, {entry['ci_high']:.{digits}f}]")


def fmt_number(value, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def provenance_footer(report: dict) -> list[str]:
    boot = report["bootstrap"]
    lines = [
        "",
        "---",
        "",
        f"Generated by `analysis/build_results.py` at {report['generated_at']} from "
        f"commit `{report['analysis_commit']['commit_short']}`"
        f"{' (DIRTY TREE)' if report['analysis_commit']['dirty'] else ''}. "
        "Regenerate rather than edit — this file is not tracked.",
        "",
        f"Intervals: percentile bootstrap, {boot['resamples']} resamples, "
        f"seed {boot['seed']}, {boot['ci_level'] * 100:.0f}% level.",
        "",
        "Source runs:",
        "",
    ]
    for source in report["source_runs"]:
        if source["conditions_all_passed"] is None:
            conditions = "no measurement-condition checks recorded"
        elif source["conditions_all_passed"]:
            conditions = "conditions passed"
        else:
            conditions = f"CONDITIONS FAILED: {', '.join(source['conditions_failed'])}"
        if source["conditions_waived"]:
            conditions += " (waived)"
        throttled = (f", throttling sampled in blocks {source['throttled_blocks']}"
                     if source["throttled_blocks"] else "")
        lines.append(
            f"- `{source['run_id']}` — {source['records_rows']} records, commit "
            f"`{source['commit_short']}`"
            f"{' (DIRTY TREE)' if source['dirty_tree'] else ''}, "
            f"shap {source['shap_version']}, {source['machine']}, {conditions}{throttled}"
        )
    return lines


def write_markdown(path: Path, title: str, prose: list[str], body: list[str],
                   report: dict) -> None:
    lines = [f"# {title}", ""] + prose + [""] + body + provenance_footer(report)
    path.write_text("\n".join(lines).rstrip() + "\n")


def write_latency_md(path: Path, report: dict) -> None:
    latency = report["latency"]
    order = report["strategy_order"]
    rows = [[
        name,
        str(latency[name]["n"]),
        fmt_ci(latency[name]["p50_ms"]),
        fmt_ci(latency[name]["p95_ms"]),
        fmt_ci(latency[name]["p99_ms"]),
        fmt_number(latency[name]["speedup_vs_exact_p50"], 1) + "x",
    ] for name in order]
    write_markdown(
        path, "SHAP strategy latency",
        ["SHAP computation time per transaction in milliseconds, excluding model "
         "inference, over the measured (non-warmup, error-free) records pooled across "
         "reps. Each cell is the percentile followed by its 95% bootstrap interval. "
         "Speedup is the ratio of exact TreeSHAP's median to this strategy's median.",
         "",
         "`async_posthoc` measures the hot path only: the explanation is computed after "
         "the response, so its latency here is the cost of deferring, not of explaining. "
         "See the deferred-lag measurement in the README for when that explanation "
         "actually arrives."],
        render_table(["strategy", "n", "p50 (ms)", "p95 (ms)", "p99 (ms)", "speedup"], rows),
        report)


def write_stability_md(path: Path, report: dict) -> None:
    spread = report["stability_spread"]
    order = [name for name in report["strategy_order"] if name in spread]
    summary = [[
        name,
        str(spread[name]["reps"]),
        fmt_number(spread[name]["p50_min_ms"]),
        fmt_number(spread[name]["p50_median_ms"]),
        fmt_number(spread[name]["p50_max_ms"]),
        fmt_number(spread[name]["p50_max_over_min"], 2) + "x",
    ] for name in order]

    per_rep = [[
        row["strategy"], row["run_id"], str(row["rep"]), str(row["n"]),
        fmt_number(row["p50_ms"]), fmt_number(row["p95_ms"]),
        str(row["position_in_rep"]) if row["position_in_rep"] is not None else "—",
        row["wall_start"] or "—",
        fmt_number(row["load_average_1m"], 2),
        "YES" if row["throttled"] else "no",
    ] for row in sorted(report["stability"],
                        key=lambda r: (report["strategy_order"].index(r["strategy"])
                                       if r["strategy"] in report["strategy_order"] else 0,
                                       r["run_id"], r["rep"]))]

    write_markdown(
        path, "Per-rep stability",
        ["The pooled percentiles in `latency.md` are only fair if the reps agree. Each "
         "strategy's median is recomputed inside each rep separately below, next to when "
         "that block ran, the machine's 1-minute load average at its start and its "
         "thermal sample — so a rep that was thermally favoured, or that ran while the "
         "machine was busy, is visible as a row rather than inferred from a widened "
         "interval.",
         "",
         "Point estimates, not intervals, and deliberately so: at the harness's five reps "
         "a cluster bootstrap over reps is too coarse to say anything, while the spread "
         "between them answers the question directly.",
         "",
         "One row per rep block — one (run, rep) pair — so selecting several runs adds "
         "rows rather than merging them.",
         "",
         "## Spread of the per-rep median",
         "",
         *render_table(["strategy", "rep blocks", "min (ms)", "median (ms)", "max (ms)",
                        "max/min"], summary),
         "",
         "## Every rep"],
        render_table(["strategy", "run", "rep", "n", "p50 (ms)", "p95 (ms)", "pos in rep",
                      "block started", "load 1m", "throttled"], per_rep),
        report)


def write_fidelity_md(path: Path, report: dict) -> None:
    fid = report["fidelity"]
    prose = [
        "Per-transaction agreement with exact TreeSHAP, joined on `tx_id`, aggregated per "
        "strategy. Exact TreeSHAP is the ground truth rather than an estimate of it: for a "
        "tree model it *is* the Shapley values. Ground-truth vectors come from each run's "
        "own `exact_tree` records, so nothing was recomputed.",
        "",
        "Every cell is the statistic followed by its 95% bootstrap interval. The metrics "
        "answer different questions and are defined in "
        "[services/inference/fidelity.py](../services/inference/fidelity.py); the one to "
        "read first is relative MAE, which is unitless. **MAE's units are log-odds**, not "
        "probability, so an MAE of 0.017 is not \"1.7% wrong\".",
    ]

    if fid["refusals"]:
        # Heading depends on whether anything survived: "refused entirely" and
        # "these runs were left out" are different facts about the page below.
        prose += [
            "",
            "## Runs refused" if fid["table"] else "## No fidelity metrics were emitted",
            "",
            "This is a correctness gate, not a warning: the runs below were refused and "
            "no number on this page is derived from them.",
            "",
        ]
        for refusal in fid["refusals"]:
            prose += [f"- `{refusal['run_id']}`: {refusal['reason']}", ""]

    if not fid["table"]:
        write_markdown(path, "Fidelity against exact TreeSHAP", prose,
                       ["No run in this selection could be compared. Re-record a run with "
                        "the current harness, which declares the output space every "
                        "strategy attributes."], report)
        return

    order = [name for name in report["strategy_order"] if name in fid["table"]]

    def rows_for(kind):
        return [[name, str(fid["table"][name]["comparisons"]),
                 str(fid["table"][name]["transactions"])] +
                [fmt_ci(fid["table"][name]["metrics"][field][kind], digits)
                 for field, _, digits in FIDELITY_FIELDS]
                for name in order]

    def headers_for(kind):
        return ["strategy", "n", "tx"] + [f"{label} ({kind})"
                                          for _, label, _ in FIDELITY_FIELDS]

    body = ["`n` counts comparisons and `tx` the distinct transactions behind them. With "
            "more than one rep every transaction is explained again in each rep, and since "
            "every strategy here is deterministic those repeats are bit-identical — so the "
            "statistics and their intervals are computed over **transactions**, averaging "
            "each transaction's repeats first. Bootstrapping the comparisons instead would "
            "resample identical copies and shrink every interval by about the square root "
            "of the rep count.",
            "",
            "## Mean over transactions", ""]
    body += render_table(headers_for("mean"), rows_for("mean"))
    body += ["", "## Median over transactions", ""]
    body += render_table(headers_for("median"), rows_for("median"))
    body += [
        "",
        f"Ground truth: {fid['meta']['ground_truth_transactions']} exact TreeSHAP vectors "
        f"in `{fid['meta']['output_space']}` space for model "
        f"`{(fid['meta']['model_sha256'] or '')[:12]}`.",
        "",
        "`exact_tree` appears as a control row: it is compared against itself, so every "
        "metric must be perfect. Anything else there means the `tx_id` join is wrong and "
        "no other row on this page can be trusted.",
        "",
        "`async_posthoc` returns an all-zero vector in the hot path by design — the real "
        "explanation is computed after the response — so its row measures that, not an "
        "approximation quality. Its relative MAE is 1.0 by construction, its Spearman is "
        "undefined (a constant vector has no ranking), and its top-5 overlap is whatever "
        "the tie-break by feature index happens to select. Read it as a placeholder.",
    ]
    if fid["meta"]["unmatched_transactions"]:
        body += [
            "",
            "Transactions dropped for want of a ground-truth vector (a strategy reached a "
            f"row `exact_tree` never explained): {fid['meta']['unmatched_transactions']}.",
        ]
    write_markdown(path, "Fidelity against exact TreeSHAP", prose, body, report)


def write_inventory_md(path: Path, report: dict) -> None:
    rows = []
    for run_id, counts in report["inventory"]["per_run"].items():
        for name in sorted(counts):
            entry = counts[name]
            rows.append([run_id, name, str(entry["records"]), str(entry["warmup"]),
                         str(entry["errors"]), str(entry["missing_timing"]),
                         str(entry["no_shap_values"]), str(entry["measured"])])
    totals = report["inventory"]["totals"]
    write_markdown(
        path, "Record inventory",
        ["What was read and what was dropped before anything was aggregated. The harness "
         "flags warmup transactions rather than discarding them, which is only worth "
         "anything if the exclusion is visible downstream — this is where it is visible.",
         "",
         f"Read {totals['records']} records; dropped {totals['warmup']} warmup and "
         f"{totals['errors']} error rows"
         + (f", plus {totals['missing_timing']} with no recorded timing"
            if totals["missing_timing"] else "")
         + f"; aggregated {totals['measured']}."
         + (f" {totals['no_shap_values']} of the measured rows carry no attribution vector "
            "and count for latency but not for fidelity."
            if totals["no_shap_values"] else "")],
        render_table(["run", "strategy", "records", "warmup", "errors", "no timing",
                      "no vector", "measured"], rows),
        report)


# ── Figure data ───────────────────────────────────────────────────────────────
def write_csv(path: Path, headers: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def write_figure_data(out_dir: Path, report: dict) -> list[Path]:
    """Tidy CSVs, one per figure the manuscript wants.

    Data rather than images on purpose: matplotlib is not a dependency of this
    repo and adding a plotting stack is a decision for whoever owns the
    manuscript, not a side effect of running the analysis. One row per mark, one
    column per channel, so any plotting tool can consume them unchanged.
    """
    latency = report["latency"]
    fid = report["fidelity"]["table"]
    written = []

    path = out_dir / "latency_vs_fidelity.csv"
    rows = []
    for name in report["strategy_order"]:
        metrics = fid.get(name, {}).get("metrics", {})

        def stat(field, kind="mean", metrics=metrics):
            entry = metrics.get(field, {}).get(kind)
            return "" if entry is None else entry["value"]

        rows.append([
            name, latency[name]["n"],
            latency[name]["p50_ms"]["value"], latency[name]["p50_ms"]["ci_low"],
            latency[name]["p50_ms"]["ci_high"], latency[name]["p95_ms"]["value"],
            latency[name]["speedup_vs_exact_p50"],
            stat("relative_mae"), stat("relative_mae", "median"),
            stat("top5_overlap"), stat("spearman_abs"), stat("sign_agreement"),
            stat("mae"),
        ])
    write_csv(path, ["strategy", "n", "p50_ms", "p50_ci_low", "p50_ci_high", "p95_ms",
                     "speedup_vs_exact_p50", "relative_mae_mean", "relative_mae_median",
                     "top5_overlap_mean", "spearman_abs_mean", "sign_agreement_mean",
                     "mae_log_odds_mean"], rows)
    written.append(path)

    path = out_dir / "latency_percentiles.csv"
    rows = [[name, f"p{q}", latency[name][f"p{q}_ms"]["value"],
             latency[name][f"p{q}_ms"]["ci_low"], latency[name][f"p{q}_ms"]["ci_high"],
             latency[name]["n"]]
            for name in report["strategy_order"] for q in (50, 95, 99)]
    write_csv(path, ["strategy", "percentile", "value_ms", "ci_low_ms", "ci_high_ms", "n"],
              rows)
    written.append(path)

    path = out_dir / "stability_per_rep.csv"
    rows = [[row["strategy"], row["run_id"], row["rep"], row["n"], row["p50_ms"],
             row["p95_ms"], row["position_in_rep"], row["wall_start"],
             row["load_average_1m"], row["throttled"]]
            for row in report["stability"]]
    write_csv(path, ["strategy", "run_id", "rep", "n", "p50_ms", "p95_ms",
                     "position_in_rep", "block_started", "load_average_1m", "throttled"],
              rows)
    written.append(path)

    if report["fidelity"]["records"]:
        path = out_dir / "fidelity_per_transaction.csv"
        fields = ["strategy", "run_id", "rep", "tx_id"] + [f for f, _, _ in FIDELITY_FIELDS]
        write_csv(path, fields,
                  [[record.get(field) for field in fields]
                   for record in report["fidelity"]["records"]])
        written.append(path)
    return written


# ── Synthetic run (smoke mode only) ───────────────────────────────────────────
# A deliberate subset of benchmark.RECORD_SCHEMA: exactly the columns a
# strategy-latency run writes. Restated here rather than imported because
# importing benchmark would pull onnxruntime, shap and pandas into what is
# otherwise a numpy-and-pyarrow script. analysis/tests asserts this schema
# against the real one so the two cannot drift apart unnoticed.
SYNTH_SCHEMA = pa.schema([
    ("run_id", pa.string()), ("rep", pa.int32()), ("strategy", pa.string()),
    ("order_index", pa.int64()), ("block_index", pa.int32()),
    ("within_block_index", pa.int32()), ("warmup", pa.bool_()), ("tx_id", pa.int64()),
    ("tx_row", pa.int32()), ("wall_start_ns", pa.int64()), ("infer_start_ns", pa.int64()),
    ("infer_end_ns", pa.int64()), ("shap_start_ns", pa.int64()),
    ("shap_end_ns", pa.int64()), ("infer_ns", pa.int64()), ("shap_ns", pa.int64()),
    ("strategy_reported_ms", pa.float64()), ("score", pa.float64()),
    ("shap_values", pa.list_(pa.float64())), ("error", pa.string()),
])

# Per-strategy synthetic behaviour: (median SHAP ms, attribution noise scale).
# The numbers are the right order of magnitude for the real strategies so a
# smoke run's output is recognisable, but they are fabricated and must never be
# quoted — see the header written into the manifest's tag.
SYNTH_PROFILE = {
    "exact_tree": (68.0, 0.0),
    "reduced_tree_50": (3.8, 0.02),
    "reduced_tree_100": (6.5, 0.012),
    "reduced_tree_200": (11.0, 0.008),
    "feature_sampled": (60.0, 0.05),
    "kernel_200": (900.0, 0.09),
    "kernel_500": (2200.0, 0.06),
    "async_posthoc": (0.008, 0.4),
}


def write_synthetic_run(run_dir: Path, *, run_id: str = "synthetic",
                        strategies=SMOKE_DESIGN["strategies"],
                        reps: int = SMOKE_DESIGN["reps"],
                        warmup: int = SMOKE_DESIGN["warmup"],
                        timed: int = SMOKE_DESIGN["timed"],
                        n_features: int = SMOKE_DESIGN["n_features"],
                        seed: int = 0,
                        output_space: str = "raw_margin_log_odds") -> dict:
    """Write a self-consistent run directory with fabricated measurements.

    This exists so the whole pipeline — load, cross-check, exclude, bootstrap,
    join on tx_id, render — is exercised on a machine that has no benchmark run
    on it: a fresh clone or CI, where docs/benchmark_runs/ is empty because it is
    gitignored. The values are invented and the manifest says so in its tag.

    The row layout mirrors benchmark.block_sequence(): the fixed warmup count
    first, cycling through the available transactions, then the timed rows in
    order.
    """
    rng = np.random.default_rng(seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    # One "true" exact attribution vector per transaction. Every strategy's
    # vector is this one plus its own noise, so fidelity has real signal to find
    # and the strategies rank in a fixed order.
    truth = {row: rng.normal(0.0, 0.5, size=n_features) for row in range(timed)}

    batch = {field.name: [] for field in SYNTH_SCHEMA}
    # A plausible wall clock (2026-01-01T00:00:00Z in ns) so the block
    # timestamps in the output read like a run rather than like 1970.
    order_index, block_index, clock = 0, 0, 1_767_225_600_000_000_000
    blocks, counts = [], {}
    execution_order = {}
    for rep in range(reps):
        # Shuffled per rep, as the harness does, so position in the rep is not
        # confounded with the strategy.
        names = list(strategies)
        rng.shuffle(names)
        execution_order[str(rep)] = names
        for name in names:
            median_ms, noise = SYNTH_PROFILE.get(name, (10.0, 0.03))
            sequence = ([(i % timed, True) for i in range(warmup)]
                        + [(i, False) for i in range(timed)])
            block_start = clock
            for within, (tx_row, is_warmup) in enumerate(sequence):
                # Warmup is slower on purpose: dropping it has to be visible in
                # the output, which it only is if it would have moved the number.
                scale = 3.0 if is_warmup else 1.0
                shap_ns = int(median_ms * 1e6 * scale * float(rng.lognormal(0.0, 0.08)))
                infer_ns = int(2e5 * float(rng.lognormal(0.0, 0.05)))
                values = (truth[tx_row] + rng.normal(0.0, noise, size=n_features)).tolist()
                batch["run_id"].append(run_id)
                batch["rep"].append(rep)
                batch["strategy"].append(name)
                batch["order_index"].append(order_index)
                batch["block_index"].append(block_index)
                batch["within_block_index"].append(within)
                batch["warmup"].append(is_warmup)
                batch["tx_id"].append(10_000 + tx_row)
                batch["tx_row"].append(tx_row)
                batch["wall_start_ns"].append(clock)
                batch["infer_start_ns"].append(clock)
                batch["infer_end_ns"].append(clock + infer_ns)
                batch["shap_start_ns"].append(clock + infer_ns)
                batch["shap_end_ns"].append(clock + infer_ns + shap_ns)
                batch["infer_ns"].append(infer_ns)
                batch["shap_ns"].append(shap_ns)
                batch["strategy_reported_ms"].append(shap_ns / 1e6)
                batch["score"].append(float(rng.uniform(0.0, 1.0)))
                batch["shap_values"].append(values)
                batch["error"].append(None)
                clock += infer_ns + shap_ns
                order_index += 1
            counts[(rep, name)] = {"warmup": warmup, "timed": timed}
            blocks.append({
                "block_index": block_index, "rep": rep, "strategy": name,
                "position_in_rep": names.index(name), "warmup": warmup, "timed": timed,
                "order_index_range": [order_index - len(sequence), order_index - 1],
                "wall_start": datetime.fromtimestamp(
                    block_start / 1e9, timezone.utc).isoformat(timespec="milliseconds"),
                "wall_start_ns": block_start, "perf_start_ns": block_start,
                "perf_end_ns": clock, "duration_ns": clock - block_start,
                "load_average_at_start": [0.2, 0.2, 0.2],
                "load_average_at_end": [0.2, 0.2, 0.2],
                "thermal_at_end": {"captured": True, "throttled": False},
            })
            block_index += 1

    records_path = run_dir / "records.parquet"
    pq.write_table(pa.table(batch, schema=SYNTH_SCHEMA), records_path)

    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "run_kind": DEFAULT_RUN_KIND,
        "tag": "SYNTHETIC — fabricated measurements, never quote these numbers",
        "status": "complete",
        "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:00:10+00:00",
        "config": {
            "model_version": "v3",
            "strategies": list(strategies),
            "output_space": output_space,
            "reps": reps,
            "warmup_per_block": warmup,
            "transactions_per_block": {name: timed for name in strategies},
            "shuffle_strategy_order": True,
            "order_seed": seed,
            "n_features": n_features,
            "execution_order": execution_order,
        },
        "measurement_conditions": {
            "note": "synthetic run; no machine was measured",
            "checks": {}, "all_passed": True, "failed": [], "waived": False,
        },
        "strategies": {name: {"class": "Synthetic", "params": {},
                              "output_space": output_space,
                              "transactions_per_rep": timed} for name in strategies},
        "blocks": blocks,
        "dataset": {"encoded_matrix": {"shape": [timed, n_features], "sha256": "0" * 64}},
        "artifacts": {"txwatch_v3_lgbm.pkl": {"path": "synthetic", "present": False,
                                              "sha256": "synthetic-" + "0" * 55}},
        "environment": {
            "git": {"commit": "0" * 40, "commit_short": "0000000", "dirty": False},
            "libraries": {"shap": "synthetic"},
            "hardware": {"machine": "synthetic", "cpu_brand": None},
        },
        "records": {
            "path": records_path.name, "format": "parquet",
            "columns": [f.name for f in SYNTH_SCHEMA],
            "rows": len(batch["run_id"]),
            "sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
        },
        "counts": {"records_written": len(batch["run_id"]), "errors": 0,
                   "blocks": block_index},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# ── Driver ────────────────────────────────────────────────────────────────────
def build(runs: list[dict], out_dir: Path, *, resamples: int, seed: int, level: float,
          cache_path: Path, skipped: list[tuple[str, str]] = ()) -> dict:
    """Everything between "runs loaded" and "files written"."""
    measured, per_run_counts = [], {}
    for run in runs:
        rows, counts = partition_records(run["table"], run["run_id"])
        measured += rows
        per_run_counts[run["run_id"]] = counts

    if not measured:
        raise SystemExit("no measured records in the selected runs — every row was warmup "
                         "or an error, so there is nothing to aggregate")

    latency = latency_table(measured, resamples, seed, level)
    stability = stability_table(measured, runs)
    records, refusals, meta = fidelity_records(runs, measured, cache_path)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "analysis/build_results.py",
        "analysis_commit": git_commit(),
        "bootstrap": {"resamples": resamples, "seed": seed, "ci_level": level,
                      "method": "percentile bootstrap"},
        "source_runs": [run_provenance(run) for run in runs],
        "source_run_ids": [run["run_id"] for run in runs],
        # Recorded so "which runs went in?" cannot be answered by omission: a
        # run left out of the tables says so here, with the reason.
        "skipped_runs": [{"run_id": run_id, "reason": reason} for run_id, reason in skipped],
        "output_space": meta.get("output_space"),
        "inventory": {"per_run": per_run_counts, "totals": total_counts(per_run_counts)},
        "latency": latency,
        "strategy_order": strategy_order(latency),
        "stability": stability,
        "stability_spread": stability_spread(stability),
        "fidelity": {
            "table": fidelity_table(records, resamples, seed, level),
            "refusals": refusals,
            "meta": meta,
            "records": records,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_inventory_md(out_dir / "inventory.md", report)
    write_latency_md(out_dir / "latency.md", report)
    write_stability_md(out_dir / "stability.md", report)
    write_fidelity_md(out_dir / "fidelity.md", report)
    figures = write_figure_data(out_dir, report)

    # summary.json carries every number in the tables plus the provenance to
    # reproduce them, so a downstream tool never has to parse the Markdown. The
    # per-transaction fidelity records are left out: they are the figure CSV's
    # job and would dwarf everything else here.
    summary = {key: value for key, value in report.items() if key != "fidelity"}
    summary["fidelity"] = {key: value for key, value in report["fidelity"].items()
                           if key != "records"}
    summary["files"] = sorted({p.name for p in out_dir.iterdir() if p.is_file()}
                              | {"summary.json"})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    report["figures"] = figures
    return report


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="*", type=Path,
                   help="run directories to analyse (default: every strategy_latency run "
                        "under docs/benchmark_runs)")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR,
                   help="where to look for runs (default: docs/benchmark_runs)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help="directory to write the tables and figure data into "
                        "(default: results/, or results/smoke/ under --smoke)")
    p.add_argument("--resamples", type=int, default=analyze_benchmark.BOOTSTRAP_RESAMPLES,
                   help="bootstrap resamples (default: "
                        f"{analyze_benchmark.BOOTSTRAP_RESAMPLES})")
    p.add_argument("--seed", type=int, default=analyze_benchmark.BOOTSTRAP_SEED,
                   help=f"bootstrap seed (default: {analyze_benchmark.BOOTSTRAP_SEED})")
    p.add_argument("--cache", type=Path, default=None,
                   help="exact TreeSHAP ground-truth cache (default: "
                        "<out>/exact_shap_cache.parquet)")
    p.add_argument("--allow-no-fidelity", action="store_true",
                   help="emit the latency tables even though a run was refused fidelity "
                        "metrics. The refusal and this waiver are recorded in the output")
    p.add_argument("--smoke", action="store_true",
                   help="CI-sized self-check: few bootstrap resamples, at most one run, "
                        "and a synthesised run if the machine has none. Exits non-zero on "
                        "a real failure")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    resamples = SMOKE_RESAMPLES if args.smoke else args.resamples
    # Smoke output goes somewhere of its own unless a directory was asked for
    # explicitly: it is one run at 200 resamples, and overwriting the real
    # tables with it would leave results/ looking finished and quotable.
    out_dir = args.out.resolve()
    if args.smoke and args.out == DEFAULT_OUT:
        out_dir = (DEFAULT_OUT / "smoke").resolve()
    cache_path = (args.cache or (out_dir / "exact_shap_cache.parquet")).resolve()

    run_dirs = [p.resolve() for p in args.run_dirs]
    skipped: list[tuple[str, str]] = []
    if not run_dirs:
        run_dirs, skipped = discover_runs(args.runs_dir)
        for run_id, reason in skipped:
            print(f"skipping {run_id}: {reason}")
    synthetic = None
    if args.smoke:
        if run_dirs:
            # One run is enough to exercise every code path, and the newest is
            # the one most likely to be in the current record schema.
            run_dirs = run_dirs[-1:]
        else:
            synthetic = out_dir / "smoke_run"
            write_synthetic_run(synthetic, run_id="smoke-synthetic")
            run_dirs = [synthetic]
            print(f"no recorded run found under {args.runs_dir}; synthesised one at "
                  f"{synthetic} (fabricated numbers, smoke check only)")
    if not run_dirs:
        print(f"no {DEFAULT_RUN_KIND} runs under {args.runs_dir}. Record one with: "
              "python services/inference/benchmark.py", file=sys.stderr)
        return 1

    print(f"reading {len(run_dirs)} run(s):")
    for run_dir in run_dirs:
        print(f"  {run_dir}")

    runs, problems = load_runs(run_dirs)
    if problems:
        print("\nFAILED consistency checks — nothing was aggregated:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    report = build(runs, out_dir, resamples=resamples, seed=args.seed,
                   level=analyze_benchmark.CI_LEVEL, cache_path=cache_path,
                   skipped=skipped)

    totals = report["inventory"]["totals"]
    print(f"\ndropped {totals['warmup']} warmup and {totals['errors']} error records "
          f"of {totals['records']}; aggregated {totals['measured']}")
    print(f"bootstrap: {resamples} resamples, seed {args.seed}, "
          f"{analyze_benchmark.CI_LEVEL * 100:.0f}% intervals\n")

    print(f"{'strategy':<18}{'n':>6}{'p50 ms':>11}{'p95 ms':>11}{'speedup':>9}"
          f"{'rel MAE':>10}")
    for name in report["strategy_order"]:
        entry = report["latency"][name]
        metrics = report["fidelity"]["table"].get(name, {}).get("metrics", {})
        rel = (metrics.get("relative_mae") or {}).get("mean")
        speedup = entry["speedup_vs_exact_p50"]
        speedup_text = f"{speedup:.1f}x" if speedup else "-"
        rel_text = f"{rel['value']:.4f}" if rel else "-"
        print(f"{name:<18}{entry['n']:>6}{entry['p50_ms']['value']:>11.3f}"
              f"{entry['p95_ms']['value']:>11.3f}{speedup_text:>9}{rel_text:>10}")

    refusals = report["fidelity"]["refusals"]
    if refusals:
        print("\nfidelity REFUSED — no fidelity number was emitted for:", file=sys.stderr)
        for refusal in refusals:
            print(f"  - {refusal['run_id']}: {refusal['reason']}", file=sys.stderr)

    print(f"\nwrote {out_dir}:")
    for path in sorted(out_dir.iterdir()):
        if path.is_file():
            print(f"  {path.name}")
    print("\nFigures: data only. matplotlib is not a dependency of this repo, so the CSVs "
          "above are the plot inputs; rendering them needs a plotting dependency decision.")

    if refusals and not (args.smoke or args.allow_no_fidelity):
        # A manuscript needs the fidelity table, so a refusal is a failure of
        # this script's purpose even though the latency tables were written.
        # --allow-no-fidelity is the recorded waiver; --smoke only ever proves
        # the pipeline runs.
        print("\nfidelity metrics could not be produced for every selected run. Re-record "
              "the run, analyse a run that declares its output space, or pass "
              "--allow-no-fidelity to accept latency-only results.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
