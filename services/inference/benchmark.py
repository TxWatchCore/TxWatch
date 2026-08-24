"""
SHAP strategy benchmark for the v3 model — fully automated, in-process.

For each SHAP strategy, measures per-transaction inference + SHAP latency
(p50/p95/p99) and the mean absolute error of its SHAP values versus exact
TreeSHAP. Runs every strategy in one process (no manual sidecar restarts),
using the same v3 artifacts and 39-feature contract the services use.

    python benchmark.py

Writes ../../docs/benchmark_results.json and ../../docs/exact_shap_cache.json.
"""
import json
import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as rt

from shap_strategies import load_strategy

# ── Config ────────────────────────────────────────────────────────────────────
MODELS_DIR = Path("../../ml/models")
DATA_DIR = Path("../../ml/data")
DOCS_DIR = Path("../../docs")

N_SAMPLES = 100
KERNEL_SAMPLES = 20        # kernel is slow — fewer samples
STRATEGIES = [
    "exact_tree",
    "reduced_tree_50",
    "reduced_tree_100",
    "reduced_tree_200",
    "feature_sampled",
    "async_posthoc",
    "kernel",
]

# v3 feature contract (must match ml/training/train_v3.py)
RAW = ["TransactionDT", "TransactionAmt", "ProductCD", "card1", "card2", "card3",
       "card4", "card5", "card6", "addr1", "addr2", "dist1", "dist2",
       "P_emaildomain", "R_emaildomain"]
FEATURES = RAW + [f"M{i}" for i in range(1, 10)] + [f"D{i}" for i in range(1, 16)]
CATEGORICAL = {"ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
               *[f"M{i}" for i in range(1, 10)]}

# ── Load v3 artifacts ───────────────────────────────────────────────────────
print("Loading v3 model + artifacts...")
session = rt.InferenceSession(str(MODELS_DIR / "txwatch_v3.onnx"))
input_name = session.get_inputs()[0].name
with open(MODELS_DIR / "txwatch_v3_lgbm.pkl", "rb") as f:
    lgbm_model = pickle.load(f)
background = np.load(MODELS_DIR / "background_v3.npy")
with open(MODELS_DIR / "encoders_v3.pkl", "rb") as f:
    encoders = pickle.load(f)


def predict_fn(X):
    preds = session.run(None, {input_name: X.astype(np.float32)})
    return np.array([p[1] for p in preds[1]])


# ── Build the 39-feature test matrix (same encoding as serving) ───────────────
print("Loading + encoding test data...")
tx = pd.read_csv(DATA_DIR / "train_transaction.csv")
idn = pd.read_csv(DATA_DIR / "train_identity.csv")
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
X_bench = X[:N_SAMPLES]
print(f"Benchmark matrix: {X_bench.shape}")


def compute_mae(a: dict, b: dict) -> float:
    return float(np.mean([abs(float(a[k]) - float(b.get(k, 0.0))) for k in a]))


# ── Run every strategy ────────────────────────────────────────────────────────
DOCS_DIR.mkdir(exist_ok=True)
results = {}
exact_cache = {}

for strategy in STRATEGIES:
    n = KERNEL_SAMPLES if strategy == "kernel" else N_SAMPLES
    samples = X_bench[:n]
    print(f"\nBenchmarking {strategy} ({n} samples)...")
    strat = load_strategy(strategy, model=lgbm_model, background_data=background,
                          predict_fn=predict_fn)

    inf_ms, shap_ms, maes = [], [], []
    for i in range(n):
        row = samples[i:i + 1]

        t0 = time.perf_counter()
        predict_fn(row)
        inf_ms.append((time.perf_counter() - t0) * 1000)

        shap_values, ms = strat.compute(row)
        shap_ms.append(ms)

        if strategy == "exact_tree":
            exact_cache[i] = shap_values
        elif strategy != "async_posthoc" and shap_values and i in exact_cache:
            maes.append(compute_mae(exact_cache[i], shap_values))

    if strategy == "exact_tree":
        with open(DOCS_DIR / "exact_shap_cache.json", "w") as f:
            json.dump({str(k): v for k, v in exact_cache.items()}, f)

    inf = np.array(inf_ms)
    shp = np.array(shap_ms)
    total = inf + shp
    results[strategy] = {
        "n_samples": n,
        "model_version": "v3",
        "n_features": len(FEATURES),
        "p50_total_ms": round(float(np.percentile(total, 50)), 3),
        "p95_total_ms": round(float(np.percentile(total, 95)), 3),
        "p99_total_ms": round(float(np.percentile(total, 99)), 3),
        "p50_shap_ms": round(float(np.percentile(shp, 50)), 3),
        "p95_shap_ms": round(float(np.percentile(shp, 95)), 3),
        "p99_shap_ms": round(float(np.percentile(shp, 99)), 3),
        "mean_mae": round(float(np.mean(maes)), 6) if maes else None,
    }
    with open(DOCS_DIR / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    r = results[strategy]
    print(f"  p50={r['p50_total_ms']}ms p95={r['p95_total_ms']}ms "
          f"shap_p50={r['p50_shap_ms']}ms MAE={r['mean_mae']}")

print("\n" + "=" * 60)
print("FINAL BENCHMARK RESULTS (v3)")
print("=" * 60)
for strategy, m in results.items():
    print(f"\n{strategy}:")
    for k, v in m.items():
        print(f"  {k}: {v}")
