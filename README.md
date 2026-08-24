# TxWatch

Real-time card-transaction fraud detection. Trains a gradient-boosted model on the IEEE-CIS Fraud Detection dataset, exports it to ONNX, and (once the service layer is built) exposes scoring, feature lookup, and audit trail over HTTP.

**Status:** ML pipeline working end-to-end. The inference, feature, and audit services are implemented and serve the **v3** model over HTTP/Kafka; the gateway and decision services remain scaffolded.

## Layout

```
txwatch/
├── ml/                     # training pipeline (working)
│   ├── training/           # train / evaluate scripts
│   ├── data/               # raw CSVs — gitignored, download separately
│   ├── models/             # trained ONNX + LightGBM + encoder artifacts (tracked)
│   └── notebooks/          # feature exploration
├── services/
│   ├── inference/          # implemented — ONNX scoring + SHAP explainability
│   ├── feature/            # implemented — v3 feature assembly, Redis velocity
│   ├── audit/              # implemented — Kafka consumer → PostgreSQL trail
│   ├── decision/           # scaffolded — threshold policy → allow/review/block
│   └── gateway/            # scaffolded — public entrypoint, idempotency
├── docs/                   # diagrams, SHAP benchmark results, adr/
├── demo_v3.py              # end-to-end walkthrough against a running stack
└── docker-compose.yml      # Redis, PostgreSQL, Kafka, Zookeeper
```

## Model

**Dataset:** IEEE-CIS Fraud Detection ([Kaggle competition](https://www.kaggle.com/competitions/ieee-fraud-detection/data)) — 590,540 transactions, 3.5% fraud base rate.

> The raw data is **not** in this repository and cannot be. Kaggle's competition rules prohibit redistributing it, so `ml/data/` is gitignored and you must download the CSVs yourself from the link above.
>
> The trained artifacts in [ml/models/](ml/models/) are derived work and *are* tracked. Precisely what that buys you:
>
> - **ONNX scoring runs from the tracked artifacts alone** — no dataset needed.
> - **SHAP explanations additionally need the background reference set**, which is a sample of 1,000 real training rows and therefore cannot be committed either. Download the CSVs, then regenerate it in one command:
>   ```zsh
>   python ml/training/make_background.py     # writes ml/models/background_v3.npy
>   ```
>   The draw is seeded (`random_state=42`, same stratified split as training), so the regenerated file is byte-identical to the one the benchmark below was measured on.
> - **Retraining** needs the dataset, naturally.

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
python training/evaluate.py     # score v1/v2/v3 on one shared held-out split
```

macOS note: LightGBM's wheel dynamically loads OpenMP. If `import lightgbm` fails with `Library not loaded: @rpath/libomp.dylib`, install it with `brew install libomp`.

### SHAP explainability benchmark

The inference service can attach SHAP top-k contributions to every decision. [services/inference/benchmark.py](services/inference/benchmark.py) measures the seven strategies against exact TreeSHAP on the v3 model, using **SHAP 0.52.0** — regenerate with `python benchmark.py` (writes [docs/benchmark_results.json](docs/benchmark_results.json)).

![SHAP strategy comparison](docs/shap_strategy_comparison.png)

`reduced_tree` (sub-sampled background) is the sweet spot — ~18× faster than exact (3.8 ms vs 67.6 ms) at ~0.017 MAE. `feature_sampled` gives no latency win, and `kernel` has the highest error; `async_posthoc` removes SHAP from the hot path entirely at the cost of an in-response explanation.

## Services

Each service is a standalone FastAPI app with its own virtualenv and pinned `requirements.txt`. They are wired together only over HTTP / Kafka — no shared Python package.

| Service | Status | Responsibility |
|---------|--------|---------------|
| [services/inference/](services/inference/) | implemented | Load `txwatch_v3.onnx`, score, attach SHAP top-k contributions |
| [services/feature/](services/feature/) | implemented | Assemble the 39-feature v3 vector, Redis velocity windows, publish decisions to Kafka |
| [services/audit/](services/audit/) | implemented | Consume decision events from Kafka, persist to PostgreSQL |
| [services/decision/](services/decision/) | scaffolded | Combine model score + rules into `allow` / `review` / `block` |
| [services/gateway/](services/gateway/) | scaffolded | Public HTTP entrypoint, idempotency key handling, request fan-out |

Decision policy currently lives in the inference sidecar (the `THRESHOLD` / `FLAG_THRESHOLD` split); extracting it is what `services/decision/` is for.

## Running the stack

**Prerequisite:** the inference sidecar loads the SHAP background set at startup and will not boot without it. It is not in the repo (see the dataset note above), so regenerate it once after downloading the CSVs:

```zsh
python ml/training/make_background.py     # writes ml/models/background_v3.npy
```

```zsh
docker compose up -d            # Redis :6380, PostgreSQL :5433, Kafka :9092

# Inference sidecar
cd services/inference && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && cp .env.example .env
uvicorn main:app --port 8001

# Feature service (separate shell)
cd services/feature && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && cp .env.example .env
uvicorn main:app --port 8002

# Audit consumer (separate shell)
cd services/audit && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && cp .env.example .env
python main.py
```

Then drive it end to end with three real IEEE-CIS transactions:

```zsh
pip install -r requirements-demo.txt
python demo_v3.py
```

Note that the ports above are non-default deliberately — Redis on 6380 and PostgreSQL on 5433 — so the stack does not collide with local installs.

## Development

**Python 3.13** throughout (see [.python-version](.python-version)), **SHAP 0.52.0** for all explainability work. Every dependency is pinned to an exact version in each service's `requirements.txt`; `scikit-learn` is held at 1.8.0 in both `ml/` and `services/inference/` because the v3 LightGBM pickle was written by that version.
