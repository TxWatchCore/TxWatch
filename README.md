# TxWatch

[![CI](https://github.com/TxWatchCore/txwatch/actions/workflows/ci.yml/badge.svg)](https://github.com/TxWatchCore/txwatch/actions/workflows/ci.yml)

Real-time card-transaction fraud detection. Trains a gradient-boosted model on the IEEE-CIS Fraud Detection dataset, exports it to ONNX, and (once the service layer is built) exposes scoring, feature lookup, and audit trail over HTTP.

**Status:** ML pipeline working end-to-end. The inference, feature, and audit services are implemented and serve the **v3** model over HTTP/Kafka; the gateway and decision services remain scaffolded.

## Layout

```
txwatch/
├── ml/                     # training pipeline (working)
│   ├── training/           # train / evaluate / make_background scripts
│   ├── data/               # raw CSVs — gitignored, download separately
│   ├── models/             # trained ONNX + LightGBM + encoder artifacts (tracked)
│   └── notebooks/          # feature exploration
├── services/
│   ├── inference/          # implemented — ONNX scoring + SHAP explainability
│   │   └── tests/          # decision policy, SHAP contract, artifacts, benchmark output
│   ├── feature/            # implemented — v3 feature assembly, Redis velocity
│   │   └── tests/          # encoding, sentinel, vector order, velocity windows
│   ├── audit/              # implemented — Kafka consumer → PostgreSQL trail
│   ├── decision/           # scaffolded — threshold policy → allow/review/block
│   └── gateway/            # scaffolded — public entrypoint, idempotency
├── .github/workflows/      # CI: lint, tests, dataset guard, compose smoke test
├── docs/                   # diagrams, SHAP benchmark results, adr/
│   └── benchmark_runs/     # raw per-run records + manifests (gitignored)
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

The inference service can attach SHAP top-k contributions to every decision. Seven strategies are compared against exact TreeSHAP on the v3 model, using **SHAP 0.52.0**, in two separate steps:

```zsh
cd services/inference
pip install -r requirements.txt -r requirements-bench.txt

python benchmark.py                  # measure and record: 5 reps × 100 transactions
python analyze_benchmark.py          # load and check the newest run
python analyze_benchmark.py --blocks # per-block timeline
```

[benchmark.py](services/inference/benchmark.py) **measures and records; it computes nothing.** Each timed transaction becomes one row in `records.parquet` — strategy, rep, position in the execution order, transaction id, monotonic start/end timestamps, latency, a warmup flag, the model score and the full SHAP vector — and every parameter that could move the numbers goes into `manifest.json` beside it: resolved strategy configs (read off the live objects, including the digest of the background rows each one actually drew), seeds, warmup count, execution order, dataset and artifact SHA-256 hashes, git commit with a `dirty` flag, library versions, hardware, load average and power state. A run lands in `docs/benchmark_runs/<run_id>/`.

[analyze_benchmark.py](services/inference/analyze_benchmark.py) is the only place aggregates are allowed to appear, so a recorded run can be re-analysed — different percentiles, warmup cut differently, drift across the execution order — without re-measuring. It currently loads a run, cross-checks the raw file against its manifest, and reports the record inventory; the latency and MAE summaries move here next.

Splitting it this way is what makes the numbers auditable: the harness cannot quietly bake in an averaging choice, and the raw file references transactions by `TransactionID` and stores only model outputs, so it is a log of the experiment rather than a copy of the un-redistributable IEEE-CIS rows.

**The experimental design sits in the defaults**, so a run is comparable by default rather than only when invoked carefully:

- **Fixed warmup, flagged not dropped.** 50 warmup transactions per strategy per rep, recorded as ordinary rows with `warmup=true`. The count does not shrink for strategies capped to fewer timed transactions (`kernel` runs 20), because warmup that varied per strategy would reintroduce the very difference in cache warming it exists to remove. The analysis step fails a run whose blocks do not each hold exactly the declared count — the exclusion is auditable rather than silent.
- **Five reps, order shuffled per rep** by a seeded RNG (`--order-seed`, default 7, recorded along with the realised order for every rep). Without it, whichever strategy runs first absorbs every cold-start cost and whichever runs last absorbs any thermal drift, and neither effect can be told apart from the strategy itself.
- **Per-block timestamps.** Every (rep, strategy) block records its wall-clock start, monotonic start/end, duration, load average at both boundaries, and a thermal sample — so a throttle that begins part way through a run is visible as the block where it appears, not as an unexplained slow tail.
- **Measurement conditions are checked, not asserted.** Before timing anything the harness verifies the machine is on mains power, out of low-power mode, not throttling, and otherwise idle (1-minute load average ≤ 0.25 × logical CPUs), and records each observation next to the claim. A failed check aborts the run; `--allow-degraded` proceeds and records both the failure and the waiver, so the manifest can never quietly claim conditions the machine did not meet.

The results below predate the split and were produced by the previous aggregate-in-harness version.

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

## Tests

174 unit tests across the two services with implemented logic — 173 passing plus one strict `xfail` documenting a known gap (see below). Each service has its own suite and virtualenv; there is no shared test environment, matching how the services are deployed.

```zsh
cd services/inference && pip install -r requirements-dev.txt && pytest    # 121 tests
cd services/feature   && pip install -r requirements-dev.txt && pytest    # 53 tests
```

Neither suite needs the IEEE-CIS dataset or the SHAP background set, so both run on a fresh clone.

| Area | What is pinned |
|------|----------------|
| [Decision policy](services/inference/tests/test_decision_policy.py) | Both tier boundaries at exactly 0.50 and 0.90, inclusive at the lower edge of the higher tier; monotonicity across the range |
| [SHAP contract](services/inference/tests/test_shap_strategies.py) | All seven strategies return 39 finite attributions plus a timing figure; `async_posthoc`'s zeros are deliberate; registry matches what the benchmark measures |
| [Artifact consistency](services/inference/tests/test_artifacts.py) | ONNX width, LightGBM feature order and the manifest agree; the ONNX export scores identically to the pickle it came from |
| [Reason codes](services/inference/tests/test_explanation.py) | Ranking by absolute contribution, direction signs, zero-contribution exclusion, top-k |
| [Benchmark output](services/inference/tests/test_benchmark_output.py) | The raw record schema carries every field an aggregate needs and no feature values; the design defaults (5 reps, 50 fixed warmup, seeded shuffle); warmup does not shrink with a strategy's transaction cap; each degraded machine condition is caught; the analysis script rejects a manifest that disagrees with its records or a block short of its declared warmup |
| [Encoding](services/feature/tests/test_encoding.py) | Unseen and absent categoricals fall back to `unknown`; the −999 sentinel; explicit zeros survive |
| [Feature vector](services/feature/tests/test_feature_vector.py) | Length and order against `feature_order_v3.txt`; changing one field moves exactly one slot |
| [Velocity windows](services/feature/tests/test_velocity.py) | Eviction at exactly one window's age, read-side exclusion without a write, per-user isolation, TTLs, graceful degradation |

**Known gap, deliberately visible:** `ProductCD` has no `unknown` class, because it had zero nulls in training and the vocabulary is built from observed values. An unrecognised product code is therefore encoded as `C` (index 0) rather than as unknown. `test_artifacts.py` carries a strict `xfail` for the contract and `test_encoding.py` pins the actual behaviour, so the gap is documented rather than silently passing. Closing it needs a retrain, which would shift the published metrics.

### Continuous integration

[CI](.github/workflows/ci.yml) runs on every push: ruff lint, both test suites on Python 3.13, and a compose-based smoke test that drives a transaction through feature → inference → Kafka → audit → PostgreSQL. The smoke test generates a synthetic background matrix, since the real one is not in the repo.

A dedicated **dataset guard** job fails the build if any `.csv`/`.parquet`/`.zip` or `background*.npy` is ever committed. It exists because checking file extensions alone once missed exactly that: the background sets were `.npy` files holding 1,000 verbatim IEEE-CIS rows each.

## Development

**Python 3.13** throughout (see [.python-version](.python-version)), **SHAP 0.52.0** for all explainability work. Every dependency is pinned to an exact version in each service's `requirements.txt`; `scikit-learn` is held at 1.8.0 in both `ml/` and `services/inference/` because the v3 LightGBM pickle was written by that version.
