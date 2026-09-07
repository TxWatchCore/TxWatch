# TxWatch

[![CI](https://github.com/TxWatchCore/txwatch/actions/workflows/ci.yml/badge.svg)](https://github.com/TxWatchCore/txwatch/actions/workflows/ci.yml)

Real-time card-transaction fraud detection. Trains a gradient-boosted model on the IEEE-CIS Fraud Detection dataset, exports it to ONNX, and (once the service layer is built) exposes scoring, feature lookup, and audit trail over HTTP.

**Status:** ML pipeline working end-to-end. The inference, feature, and audit services are implemented and serve the **v3** model over HTTP/Kafka; the gateway and decision services remain scaffolded.

**Design decisions are recorded as [ADRs](docs/adr/).** Several of the choices below look wrong at a glance — the deployed model has the *lower* offline AUC, a benchmarked strategy provides no speedup and is kept anyway, every fidelity interval was deliberately widened by 2.25× — and each record carries the context and the cost. Start with [ADR-0002](docs/adr/0002-serve-v3-on-suppliable-features-not-v2-on-all-features.md) (why v3, not v2) and [ADR-0005](docs/adr/0005-all-attributions-are-log-odds.md) (why every attribution is in log-odds).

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
│   │   └── tests/          # decision policy, SHAP contract, artifacts, benchmark, lag, fidelity
│   ├── feature/            # implemented — v3 feature assembly, Redis velocity
│   │   └── tests/          # encoding, sentinel, vector order, velocity windows
│   ├── audit/              # implemented — Kafka consumer → PostgreSQL trail
│   ├── decision/           # scaffolded — threshold policy → allow/review/block
│   └── gateway/            # scaffolded — public entrypoint, idempotency
├── analysis/               # build_results.py — every table and figure input
├── .github/workflows/      # CI: lint, tests, dataset guard, results builder, compose smoke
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

The inference service can attach SHAP top-k contributions to every decision. Eight strategy configurations are compared against exact TreeSHAP on the v3 model, using **SHAP 0.52.0**, in two separate steps:

```zsh
cd services/inference
pip install -r requirements.txt -r requirements-bench.txt

python benchmark.py                  # measure and record: 5 reps × 100 transactions
python analyze_benchmark.py          # load and check the newest run
python analyze_benchmark.py --blocks # per-block timeline
```

[benchmark.py](services/inference/benchmark.py) **measures and records; it computes nothing.** Each timed transaction becomes one row in `records.parquet` — strategy, rep, position in the execution order, transaction id, monotonic start/end timestamps, latency, a warmup flag, the model score and the full SHAP vector — and every parameter that could move the numbers goes into `manifest.json` beside it: resolved strategy configs (read off the live objects, including the digest of the background rows each one actually drew), seeds, warmup count, execution order, dataset and artifact SHA-256 hashes, git commit with a `dirty` flag, library versions, hardware, load average and power state. A run lands in `docs/benchmark_runs/<run_id>/`.

[analyze_benchmark.py](services/inference/analyze_benchmark.py) is the only place aggregates are allowed to appear, so a recorded run can be re-analysed — different percentiles, warmup cut differently, drift across the execution order — without re-measuring. It loads a run, cross-checks the raw file against its manifest, reports the record inventory, and — for the `async_lag` runs described below — computes the deferred-explanation distribution with bootstrap confidence intervals.

[analysis/build_results.py](analysis/build_results.py) is the last step, and the reason no number in the write-up is typed by hand. It reads one or more recorded runs — never re-measuring anything — and writes into `results/`: per-strategy p50/p95/p99 latency with seeded percentile-bootstrap intervals, a per-rep stability table pairing each rep's own median with that block's timestamp, load average and thermal sample, fidelity against exact TreeSHAP joined per transaction on `TransactionID`, a record inventory stating exactly how many warmup and error rows were dropped, a machine-readable `summary.json` carrying every number with its provenance, and tidy CSVs as figure inputs.

```zsh
pip install -r analysis/requirements.txt
python analysis/build_results.py                             # every complete run
python analysis/build_results.py docs/benchmark_runs/<run>   # one run — use this to publish
python analysis/build_results.py --smoke                     # CI-sized self-check, ~1 s
```

With no arguments it pools every complete run it can find, which is what makes tail percentiles estimable across identical configurations but also mixes machine states when the runs are not identical. **A published latency table should name the single run it came from**; the per-rep stability table is keyed by `(run, rep)` so any mixing is visible as extra rows rather than a silently widened interval, and every output lists its source run ids.

Two things it refuses to do. It will not emit fidelity numbers for a run whose strategies do not declare the output space they attribute, because such a run predates the alignment described above and its kernel figures are meaningless — `--allow-no-fidelity` is the recorded waiver. And it aggregates fidelity over **transactions rather than measurements**: every strategy is deterministic, so a five-rep run explains each transaction five times and gets five bit-identical vectors, and bootstrapping those as independent observations would shrink every fidelity interval by about √5. Collapsing them first widened the intervals by 2.25× without moving a single point estimate.

`results/` is gitignored: every file names the runs, commit and bootstrap seed it came from, and a committed table would outlive the run it was computed from with no way to tell.

Splitting it this way is what makes the numbers auditable: the harness cannot quietly bake in an averaging choice, and the raw file references transactions by `TransactionID` and stores only model outputs, so it is a log of the experiment rather than a copy of the un-redistributable IEEE-CIS rows.

**The experimental design sits in the defaults**, so a run is comparable by default rather than only when invoked carefully:

- **Fixed warmup, flagged not dropped.** 50 warmup transactions per strategy per rep, recorded as ordinary rows with `warmup=true`. The count does not shrink for strategies capped to fewer timed transactions (`kernel_*` runs 20 by default), because warmup that varied per strategy would reintroduce the very difference in cache warming it exists to remove. The analysis step fails a run whose blocks do not each hold exactly the declared count — the exclusion is auditable rather than silent.
- **Five reps, order shuffled per rep** by a seeded RNG (`--order-seed`, default 7, recorded along with the realised order for every rep). Without it, whichever strategy runs first absorbs every cold-start cost and whichever runs last absorbs any thermal drift, and neither effect can be told apart from the strategy itself.
- **Per-block timestamps.** Every (rep, strategy) block records its wall-clock start, monotonic start/end, duration, load average at both boundaries, and a thermal sample — so a throttle that begins part way through a run is visible as the block where it appears, not as an unexplained slow tail.
- **Measurement conditions are checked, not asserted.** Before timing anything the harness verifies the machine is on mains power, out of low-power mode, not throttling, and otherwise idle (1-minute load average ≤ 0.25 × logical CPUs), and records each observation next to the claim. A failed check aborts the run; `--allow-degraded` proceeds and records both the failure and the waiver, so the manifest can never quietly claim conditions the machine did not meet.

#### Output space: all attributions are log-odds

**Every strategy attributes the model's raw margin (log-odds), not its probability.** This is stated here because it is load-bearing for every error figure below, and because getting it wrong is invisible: attributions from the two spaces have the same shape and both look plausible.

For a LightGBM binary classifier, TreeSHAP's native output is the raw margin — `sum(attributions) + expected_value` reconstructs it, and a sigmoid over that gives the risk score the decision policy thresholds on. KernelSHAP, being model-agnostic, explains whatever its prediction function returns, and it was wrapped around `predict_proba`. So it explained probability while every tree strategy explained log-odds, and every MAE between them was a subtraction across incompatible units. The two spaces differ by roughly the slope of the sigmoid at the prediction, which is why `kernel` appeared to have "the lowest error" on a scale where its values were simply smaller.

`load_strategy` now hands the kernel strategies `logit(p)` rather than `p` — verified equal to LightGBM's own `raw_score` output to within float32 precision, which keeps KernelSHAP model-agnostic and pointed at the served ONNX artifact while explaining the space TreeSHAP explains. Every strategy declares its space in `config()["output_space"]`, the harness refuses to run a set that disagrees, and `fidelity.check_same_space()` refuses to compute metrics for a run that predates the alignment. **An MAE in these units is not an error in risk score**, which is why relative MAE is the headline fidelity metric.

#### KernelSHAP configuration is pinned, not defaulted

Three knobs govern what KernelSHAP produces, and all three are now named, recorded per run, and none is left to a library default:

- **`nsamples`** — two named configurations, `kernel_200` and `kernel_500`, so the accuracy/latency trade-off is a curve rather than one arbitrary point. They differ in nothing else.
- **background** — `background_k=100` reference points drawn by a seeded subsample of real rows, with the drawn indices' SHA-256 recorded. k-means summarisation is implemented and selectable but not the default: 14 of these 39 features are label-encoded categoricals, and the centroid of category codes 3 and 8 is 5.5, a value no transaction can have. The same helper draws `reduced_tree_*`'s background, so background construction is not a confound when kernel and tree results are compared.
- **`l1_reg`** — shap 0.52 defaults this to `num_features(10)`, which silently returns a **sparse** explanation: 10 of 39 features get a value and the remaining 29 are exactly zero. Against dense exact TreeSHAP that is a different estimand, not an approximation of it, and it is scored as failure — a zeroed attribution matches no direction, so sign agreement collapses. Measured on one transaction, the default cost relative MAE 0.41 versus 0.16 dense, Spearman 0.69 versus 0.95, and sign agreement 0.26 versus 0.92. Pinned to `0.0`.

Between the output space and `l1_reg`, the previously published conclusion that `kernel` was the least accurate strategy was an artefact of two unexamined library defaults.

#### Fidelity metrics

Exact TreeSHAP is the ground truth — for a tree model it *is* the Shapley values, not an estimate of them — and it is cached per transaction keyed by `(model SHA-256, tx_id)` so retraining the model misses rather than silently redefining "exact". [fidelity.py](services/inference/fidelity.py) scores each approximation five ways, because "how good is this explanation?" has more than one answer:

| Metric | What it answers |
|---|---|
| MAE | Mean absolute deviation per feature, in log-odds. Interpretable only alongside the units. |
| **Relative MAE** | MAE over the mean absolute exact attribution for that transaction. Unitless, so it is comparable across transactions whose explanations differ in overall scale. |
| Top-5 overlap | How many of exact's five strongest features the approximation also ranks top-five, over 5. Matches what the sidecar actually ships, since `build_explanation` returns top-k reason codes. |
| Spearman rho over \|values\| | Rank correlation of attribution **magnitudes**, deliberately not signed values: operationally "importance" means how strongly a feature moved the decision, and reason codes are ranked by absolute contribution. Direction is checked separately. |
| Sign agreement | Fraction of matching directions, restricted to features whose exact attribution exceeds 1% of that transaction's mean absolute attribution. Unrestricted, the metric is dominated by near-zero features where the sign is numerical noise, penalising good approximations for coin-flipping on attributions that round to nothing. |

Each returns `None` rather than a misleading number where it is undefined — relative MAE against an all-zero explanation, Spearman over a constant magnitude vector, sign agreement when nothing clears epsilon.

#### `feature_sampled` cannot be faster, and now we know why

The anomaly was that `feature_sampled` showed no latency win over exact TreeSHAP despite reporting only its top 20 features. Profiling settles it as **structural, not an implementation defect**: top-k is a reporting reduction applied to a finished explanation. `compute` runs the full interventional TreeSHAP and then overwrites the non-top-k entries with zero, so the two strategies construct bit-identical explainers and produce bit-identical values before masking. Interventional TreeSHAP's cost is driven by trees, leaves, depth and background rows, computed for all features in a single C pass; the number of features subsequently *reported* is not an input to it. Measured latency is flat in `top_k` (60.4 ms at `top_k=1` versus 64.2 ms at `top_k=39`, i.e. noise) and linear in background rows (1.9 ms at 25 rows rising to 60.4 ms at 1000, ~60 µs per row). Its apparent p99 tail is not a property of the strategy either: in a strictly interleaved paired A/B the per-call difference against exact_tree is +0.29% (Wilcoxon *p* = 0.149), tail excursions coincide between the two strategies 7× more often than chance, and zero garbage collections occur inside the timed window. The tail is machine noise that the old no-warmup harness attributed to whichever strategy happened to run during it. The strategy is kept as the measured demonstration of the general point: reducing what an explanation *reports* buys nothing unless it also reduces what the explainer *computes*.

One real inefficiency did fall out of the profiling and is fixed: ranking features for top-k selection used the 1000-row interventional explainer, costing 6.3 s of construction. Ranking needs no background, so it now uses the path-dependent explainer — 0.39 s, a bit-identical top-20 set, and no effect on any attribution.

#### Results (provisional — latency only)

Five reps × 100 transactions per configuration, 6,000 raw records. **The latency column is not publishable** — the machine was not idle and the run's own manifest records the waiver — but fidelity does not depend on machine load at all, only on sample size, and it is stable against the n=50 pilot to within 0.004 relative MAE. Latency is p50 with a 95% percentile-bootstrap CI over the pooled non-warmup measurements:

| strategy | p50 ms | relative MAE | top-5 overlap | Spearman ρ | sign agreement |
|---|---|---|---|---|---|
| exact_tree | 71.7 [70.0, 73.0] | — (ground truth) | 1.00 | 1.000 | 1.000 |
| reduced_tree_50 | 3.9 [3.8, 4.0] | 0.182 | 0.88 | 0.931 | 0.966 |
| reduced_tree_100 | 7.5 [7.3, 7.8] | 0.099 | 0.94 | 0.955 | 0.959 |
| reduced_tree_200 | 15.6 [15.0, 16.0] | 0.070 | 0.97 | 0.981 | 0.987 |
| feature_sampled | 70.9 [69.2, 73.2] | 0.140 | 0.96 | 0.798 | 0.516 |
| kernel_200 | 43.4 [42.5, 44.3] | 0.201 | 0.93 | 0.875 | 0.864 |
| kernel_500 | 105.4 [95.9, 112.8] | 0.139 | 0.94 | 0.912 | 0.900 |
| async_posthoc | 0.01 | 1.000 | 0.41 | — | 0.000 |

From run `20260903T163939Z-39126f3-23bf95-full_degraded`. This table is a snapshot for the reader; the authoritative version is regenerated from the raw records by `python analysis/build_results.py`, which writes every table and figure input into `results/` with the source run ids, commit, output space and bootstrap seed attached. Nothing downstream should be hand-copied from here.

**The ranking metrics and the error metric disagree about `reduced_tree_50`, and that is the substantive result.** Against `reduced_tree_200` it is 2.61× worse on relative MAE, but retains 91.5% of its top-5 overlap, 95.0% of its Spearman correlation, and 97.8% of its sign agreement — at a quarter of the latency. Magnitude error is the metric that punishes a small background most, and it is the metric that matters least for what the sidecar actually ships, which is a ranked list of five reason codes with directions. A conclusion drawn from MAE alone understates `reduced_tree_50` substantially.

**The per-rep spread is why the reps exist.** Every strategy's p50 was roughly 30% higher in reps 0-1 than in reps 2-4 — `exact_tree` ran 82.5, 83.9, 69.2, 62.0, 67.3 ms by rep, and `kernel_500` 137, 139, 92, 81, 84 ms. The effect is uniform across strategies and aligned by rep rather than by strategy, which is exactly what the per-rep shuffle makes visible: had the order been fixed, whichever strategies happened to sit early in the run would have absorbed the whole drift and it would have been indistinguishable from those strategies being slower. This is also why the analysis reports per-rep percentiles alongside pooled CIs rather than only the pooled figure.

`async_posthoc`'s row is its hot path, which returns zeros by design — relative MAE 1.0 is the correct score for explaining nothing. Its real explanation arrives about 8 ms later (see below), and scoring that deferred computation over the same 50 transactions gives relative MAE 0.116, top-5 overlap 0.92, Spearman 0.953 and sign agreement 0.943: statistically indistinguishable from `reduced_tree_100`, as it should be, since both explain against a 100-row background.

Two things to note before the full run replaces these. `feature_sampled` looks competitive on relative MAE (0.137) precisely because it reproduces exact magnitudes on the 20 features it keeps — but it zeroes the other 19, which is why its sign agreement is 0.517, close to the 20/39 ceiling that zeroing implies. And `kernel_500` at 0.140 relative MAE is no longer the least accurate strategy; with the two defaults pinned it is competitive with `reduced_tree_100`.

#### Runtime budget

The estimate that justified planning overnight runs does not survive measurement. KernelSHAP's cost is dominated by model evaluations — `nsamples × background_k`, so 20,000 per transaction for `kernel_200` and 50,000 for `kernel_500` — but those are batched into a single ONNX call across 12 cores, giving 35 ms and 84 ms per transaction rather than minutes. Extrapolated from the pilot's recorded per-transaction medians, a full run of **5 reps × (50 warmup + 100 timed) transactions for all eight configurations is about 3.3 minutes of measurement**, not days. `kernel_*` does not need its 20-transaction cap at that budget.

The superseded results below were produced by the pre-split harness, before the output space was aligned and `l1_reg` pinned. **The `kernel` row in them is invalid** for both reasons, and none of the runs kept per-transaction records, so they cannot be re-analysed — only re-measured.

![SHAP strategy comparison](docs/shap_strategy_comparison.png)

#### When does an `async_posthoc` explanation actually arrive?

`async_posthoc`'s 0.008 ms hot path is only half the story: the explanation is not in the response, so the strategy is only usable if it arrives soon after. That interval is a property of the serving framework, not of SHAP, so the sidecar records it directly — enqueue instant, task-start instant, completion instant, and the number of explanations already in flight — and exposes the log at `GET /shap_lag`. [scripts/measure_async_lag.py](services/inference/scripts/measure_async_lag.py) drives a live sidecar, joins the server's lag log onto its own requests by transaction id, and writes the same run format `benchmark.py` writes.

```zsh
# terminal 1
cd services/inference && SHAP_STRATEGY=async_posthoc uvicorn main:app --port 8001
# terminal 2
python scripts/measure_async_lag.py --requests 200 --warmup 50
```

Measured over 200 requests at concurrency 1 (Apple M3 Pro, 39-feature v3, 100-row background), with 95% confidence intervals from a seeded percentile bootstrap:

| | p50 | p95 | p99 |
|---|---|---|---|
| **Lag: enqueue → explanation available** | 7.6 ms [7.5, 7.7] | 10.1 ms [9.3, 10.7] | 11.5 ms [10.4, 12.8] |
| of which queueing | 0.15 ms | 0.32 ms | — |
| of which computation | 7.4 ms | 9.9 ms | — |

So the claim `async_posthoc` supports is **"the explanation is available about 8 ms after the response, 10 ms at p95"** — and because the interval is timed from enqueue, which precedes the response write, those are upper bounds. Almost all of it is computation, not queueing.

**The important caveat is what the same instrumentation revealed about throughput.** `inflight_at_dispatch` never exceeded 1 even when the driver held 8 requests open, because `/infer` and the background task are both `async def` doing blocking CPU work, so everything serialises on the one event loop. The deferred SHAP is therefore off the *reported* response latency (`shap_ms` 0.0, server-side `total_ms` ~0.05 ms) but still on the service's critical path: the next request waits for the previous transaction's explanation. Client-visible round trip was 7.8 ms at concurrency 1 and 62.4 ms at concurrency 8 — 8× the same ~7.7 ms service time, with throughput pinned near 130 req/s either way. Running the deferred work in the threadpool (a sync `def` task) is the obvious next comparison and is not yet measured.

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

318 unit tests — 317 passing plus one strict `xfail` documenting a known gap (see below). Each service has its own suite and virtualenv, and the analysis has a third; there is no shared test environment, matching how the components are deployed.

```zsh
cd services/inference && pip install -r requirements-dev.txt && pytest    # 213 tests
cd services/feature   && pip install -r requirements-dev.txt && pytest    # 53 tests
pip install -r analysis/requirements.txt pytest && pytest analysis/tests    # 52 tests
```

None of the three suites needs the IEEE-CIS dataset or the SHAP background set, so all run on a fresh clone.

| Area | What is pinned |
|------|----------------|
| [Decision policy](services/inference/tests/test_decision_policy.py) | Both tier boundaries at exactly 0.50 and 0.90, inclusive at the lower edge of the higher tier; monotonicity across the range |
| [SHAP contract](services/inference/tests/test_shap_strategies.py) | All seven strategies return 39 finite attributions plus a timing figure; `async_posthoc`'s zeros are deliberate; registry matches what the benchmark measures |
| [Artifact consistency](services/inference/tests/test_artifacts.py) | ONNX width, LightGBM feature order and the manifest agree; the ONNX export scores identically to the pickle it came from |
| [Reason codes](services/inference/tests/test_explanation.py) | Ranking by absolute contribution, direction signs, zero-contribution exclusion, top-k |
| [Benchmark output](services/inference/tests/test_benchmark_output.py) | The raw record schema carries every field an aggregate needs and no feature values; the design defaults (5 reps, 50 fixed warmup, seeded shuffle); warmup does not shrink with a strategy's transaction cap; each degraded machine condition is caught; the analysis script rejects a manifest that disagrees with its records or a block short of its declared warmup |
| [Deferred-explanation lag](services/inference/tests/test_async_lag.py) | Queueing and computation account for the whole lag; queue depth tracks outstanding explanations across threads; buffer overflow is counted, not silent; bootstrap intervals are reproducible, widen with spread, and report no interval for a single observation instead of a fake one |
| [Fidelity metrics](services/inference/tests/test_fidelity.py) | Every metric on hand-computed vectors: relative MAE makes two scales comparable, top-5 overlap counts membership not order, Spearman matches a hand-computed rho and is undefined for a constant vector, sign agreement excludes noise-level features (and the same case scores 0.5 without that restriction); ground truth misses for a different model hash rather than lying |
| [Output space](services/inference/tests/test_shap_strategies.py) | Every strategy declares the same space; attributions reconstruct the raw margin and not the probability; the logit wrapper reproduces LightGBM's raw score and survives saturated probabilities; kernel explains all 39 features rather than an `l1_reg` subset |
| [Results builder](analysis/tests/test_build_results.py) | Warmup and error rows are excluded and counted; a run that declares no output space is refused rather than scored; repeated measurements of one transaction collapse to one value, so rep count cannot narrow a fidelity interval; tables stay rectangular and every emitted number carries its provenance |
| [Encoding](services/feature/tests/test_encoding.py) | Unseen and absent categoricals fall back to `unknown`; the −999 sentinel; explicit zeros survive |
| [Feature vector](services/feature/tests/test_feature_vector.py) | Length and order against `feature_order_v3.txt`; changing one field moves exactly one slot |
| [Velocity windows](services/feature/tests/test_velocity.py) | Eviction at exactly one window's age, read-side exclusion without a write, per-user isolation, TTLs, graceful degradation |

**Known gap, deliberately visible:** `ProductCD` has no `unknown` class, because it had zero nulls in training and the vocabulary is built from observed values. An unrecognised product code is therefore encoded as `C` (index 0) rather than as unknown. `test_artifacts.py` carries a strict `xfail` for the contract and `test_encoding.py` pins the actual behaviour, so the gap is documented rather than silently passing. Closing it needs a retrain, which would shift the published metrics.

### Continuous integration

[CI](.github/workflows/ci.yml) runs on every push: ruff lint, both test suites on Python 3.13, and a compose-based smoke test that drives a transaction through feature → inference → Kafka → audit → PostgreSQL. The smoke test generates a synthetic background matrix, since the real one is not in the repo.

A dedicated **dataset guard** job fails the build if any `.csv`/`.parquet`/`.zip` or `background*.npy` is ever committed. It exists because checking file extensions alone once missed exactly that: the background sets were `.npy` files holding 1,000 verbatim IEEE-CIS rows each.

## Development

**Python 3.13** throughout (see [.python-version](.python-version)), **SHAP 0.52.0** for all explainability work. Every dependency is pinned to an exact version in each service's `requirements.txt`; `scikit-learn` is held at 1.8.0 in both `ml/` and `services/inference/` because the v3 LightGBM pickle was written by that version.
