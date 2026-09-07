# ADR-0004: Raw data and the SHAP background set stay out of the repository; derived artifacts are tracked

- **Status:** Accepted
- **Anchored at:** `6957a90` (2026-08-24) — "Remove SHAP background sets from the repo —
  they are raw IEEE-CIS rows"
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

Kaggle's competition rules for IEEE-CIS Fraud Detection prohibit redistributing the
dataset, so `train_transaction.csv` and `train_identity.csv` cannot be committed. That much
was obvious and `ml/data/` was gitignored from early on.

The non-obvious case is the SHAP background reference set. It is a `.npy` file of 1,000
rows, it looks like a model artifact, it sits next to the ONNX exports in `ml/models/`, and
it was committed on that basis. It is not an artifact: it is 1,000 verbatim IEEE-CIS
transactions in an array. An extension-based check for `.csv` / `.parquet` / `.zip` passed
it, which is precisely how it got in.

## Decision

Three tiers, by whether a file is derived work or a copy of the data:

- **Not committed, cannot be:** `ml/data/*.csv` (the dataset) and
  `ml/models/background*.npy` (verbatim rows wearing an artifact's file extension).
- **Committed:** the trained ONNX exports, LightGBM pickles, encoders, and
  `feature_order_v3.txt`. These are derived work.
- **Not committed because regenerable:** `docs/benchmark_runs/` and `results/` — see
  [ADR-0008](0008-separate-measurement-from-analysis.md).

A dedicated CI **dataset guard** job fails the build if any `.csv`, `.parquet`, `.zip` or
`background*.npy` is ever committed. The guard names `background*.npy` explicitly rather
than relying on extension classes, because that is the case that already escaped once.

## Consequences

- **ONNX scoring runs from the tracked artifacts alone** — no dataset needed. This is what
  makes the deployed service inspectable by someone who has not signed up to Kaggle.
- **SHAP explanations do not.** The sidecar loads the background set at startup and will
  not boot without it, so any reproduction involving explanations has a mandatory manual
  step: download the CSVs, then `python ml/training/make_background.py`.
- The regeneration is seeded (`random_state=42`, the same stratified split as training),
  so the rebuilt file is byte-identical to the one the benchmark was measured against. The
  reproduction path is therefore exact, not merely equivalent.
- **A literal one-command reproduction is not achievable** for the explainability results,
  and no amount of tooling changes that — the blocker is a licence, not a script. Any
  repro entry point should fail fast with a clear message when `ml/data/` is empty rather
  than promise a single command it cannot honour.
- CI's compose smoke test generates a *synthetic* background matrix, since the real one is
  absent. This keeps CI honest about what it is testing: the wiring, not the attributions.
- All three test suites run on a fresh clone with no dataset and no background set.

## References

- [.gitignore](../../.gitignore)
- [.github/workflows/ci.yml](../../.github/workflows/ci.yml) — dataset guard job
- [ml/training/make_background.py](../../ml/training/make_background.py)
- [README.md](../../README.md) — the dataset note under "Model", "Continuous integration"
