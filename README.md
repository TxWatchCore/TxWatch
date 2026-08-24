# TxWatch

Real-time card-transaction fraud detection. Trains a gradient-boosted model on the IEEE-CIS Fraud Detection dataset, exports it to ONNX, and (once the service layer is built) exposes scoring, feature lookup, and audit trail over HTTP.

**Status:** ML pipeline working end-to-end. The inference, feature, and audit services are implemented and serve the **v3** model over HTTP/Kafka; the gateway and decision services remain scaffolded.

## Layout

```
txwatch/
├── ml/                     # training pipeline (working)
│   ├── training/           # train / evaluate scripts
│   ├── data/               # raw CSVs, gitignored
│   ├── models/             # trained ONNX + encoder artifacts
│   └── notebooks/          # feature exploration
├── services/               # runtime services (scaffolded)
│   ├── inference/          # ONNX scoring + SHAP explainability
│   ├── feature/            # Redis-backed velocity features
│   ├── decision/           # threshold policy → allow/review/block
│   ├── gateway/            # public entrypoint, idempotency
│   └── audit/              # Kafka consumer → PostgreSQL trail
├── docs/adr/               # architecture decision records
└── docker-compose.yml      # local stack (empty for now)
```

## Model

**Dataset:** IEEE-CIS Fraud Detection ([Kaggle competition](https://www.kaggle.com/competitions/ieee-fraud-detection/data)) — 590,540 transactions, 3.5% fraud base rate.

**Algorithm:** LightGBM classifier, `scale_pos_weight` set to the negative/positive ratio to handle class imbalance. Exported to ONNX via `onnxmltools` so the inference service can run without Python.

Three model versions live in [ml/models/](ml/models/):

Held-out metrics (reproduce with `python training/evaluate.py` — same stratified split, `random_state=42`):

| Version | Features | ROC-AUC | Threshold | Precision | Recall | Notes |
|---------|----------|---------|-----------|-----------|--------|-------|
| v1      | 18 curated (incl. obfuscated C/V) | 0.896 | 0.83 | 0.632 | 0.449 | not servable — depends on features unavailable at inference |
| v2      | full IEEE-CIS (432) | 0.948* | 0.83 | 0.724 | 0.598 | *offline only; collapses to ~0.66 AUC in production (413/432 features unavailable) |
| **v3 (deployed)** | **39 real, suppliable** | **0.928** | **0.90** | **0.707** | **0.347** | raw txn/card/email + M-match flags + D-recency |

**Why v3, not v2?** v2 scores 432 features but a live payment request only carries ~19 of them; the rest were zero-padded, degrading the *served* model to ~0.66 AUC / 5% precision. v3 trains only on features the `/score` request actually supplies, so its held-out accuracy is what it delivers in production — and every SHAP explanation cites a real, present signal.

**Operating threshold (0.90)** is tuned toward precision: auto-BLOCK only when confident (71% precision), route the 0.50–0.90 band to review (FLAG), APPROVE below. See [precision_recall_curve_v3.png](ml/models/precision_recall_curve_v3.png).

### Training

```zsh
cd ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# place train_transaction.csv and train_identity.csv into ml/data/
python training/train.py        # curated 18-feature v1
python training/train_full.py   # full-feature v2
python training/train_v3.py     # deployed 39-feature v3 (real, suppliable features)
python training/evaluate.py     # compare v1 vs v2 on held-out split
```

macOS note: LightGBM's wheel dynamically loads OpenMP. If `import lightgbm` fails with `Library not loaded: @rpath/libomp.dylib`, install it with `brew install libomp`.

### SHAP explainability benchmark

The inference service can attach SHAP top-k contributions to every decision. [services/inference/benchmark.py](services/inference/benchmark.py) measures the seven strategies against exact TreeSHAP on the v3 model — regenerate with `python benchmark.py` (writes [docs/benchmark_results.json](docs/benchmark_results.json)).

![SHAP strategy comparison](docs/shap_strategy_comparison.png)

`reduced_tree` (sub-sampled background) is the sweet spot — ~18× faster than exact (3.8 ms vs 67.6 ms) at ~0.017 MAE. `feature_sampled` gives no latency win, and `kernel` has the highest error; `async_posthoc` removes SHAP from the hot path entirely at the cost of an in-response explanation.

## Services (roadmap)

Each service is a standalone FastAPI app. They are wired together only over HTTP / Kafka; no shared Python package.

| Week | Service | Responsibility |
|------|---------|---------------|
| 2 | [services/inference/](services/inference/) | Load `txwatch_v*.onnx`, run scoring, attach SHAP top-k contributions |
| 3 | [services/feature/](services/feature/) | Redis-backed velocity windows (count / amount over rolling windows) |
| 3 | [services/decision/](services/decision/) | Combine model score + rules into `allow` / `review` / `block` |
| 3 | [services/gateway/](services/gateway/) | Public HTTP entrypoint, idempotency key handling, request fan-out |
| 4 | [services/audit/](services/audit/) | Consume decision events from Kafka, persist to PostgreSQL |

## Development

Python 3.13. Each service will carry its own `pyproject.toml` and virtualenv — deliberately no monorepo tooling until we have more than one service to share.

Local dependencies (Redis, Kafka, PostgreSQL) will be brought up via [docker-compose.yml](docker-compose.yml) once the audit and feature services need them.
