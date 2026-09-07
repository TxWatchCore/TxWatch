# ADR-0006: KernelSHAP's three governing knobs are pinned and recorded, never left to library defaults

- **Status:** Accepted
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

KernelSHAP's output is governed by three parameters, and a benchmark that accepts the
library's defaults for any of them is measuring the library's defaults rather than the
method. One of the three defaults in shap 0.52.0 does not approximate exact TreeSHAP at
all — it computes a different quantity.

`l1_reg` defaults to `num_features(10)`, which returns a **sparse** explanation: 10 of the
39 features receive a value and the other 29 are exactly zero. Against dense exact
TreeSHAP that is a different estimand, not a worse estimate of the same one. It also scores
as catastrophic failure for reasons that have nothing to do with accuracy — a zeroed
attribution matches no direction, so sign agreement collapses toward chance.

## Decision

All three knobs are named, recorded per run, and none is defaulted:

- **`nsamples`** — two named configurations, `kernel_200` and `kernel_500`, identical in
  every other respect, so the accuracy/latency trade-off is a curve rather than one
  arbitrary point.
- **background** — `background_k=100` reference points drawn by a seeded subsample of real
  rows, with the SHA-256 of the drawn indices recorded in the run manifest. The *same*
  helper draws `reduced_tree_*`'s background, so background construction is not a confound
  when kernel and tree results are compared.
- **`l1_reg`** — pinned to `0.0`, i.e. dense.

k-means background summarisation is implemented and selectable but is **not** the default:
14 of these 39 features are label-encoded categoricals, and the centroid of category codes
3 and 8 is 5.5 — a value no transaction can have. Summarising here would place reference
points in regions of feature space that do not exist.

## Consequences

- Kernel results are reproducible from the manifest alone, down to which background rows
  were drawn.
- Together with [ADR-0005](0005-all-attributions-are-log-odds.md), this retires the
  earlier conclusion that `kernel` was the least accurate strategy. That conclusion was an
  artefact of two unexamined library defaults, and saying so plainly is more useful than
  quietly publishing corrected numbers.
- Pinning `l1_reg` to dense costs latency — every one of 39 features is estimated. This is
  the correct trade for a fidelity comparison; a deployment optimising for speed might
  choose otherwise, and would then need to state that its explanations are sparse.
- The k-means path stays in the code as a selectable option with its objection recorded
  here, rather than being deleted. A dataset without label-encoded categoricals would
  reasonably turn it on.

## Evidence

Measured on a single transaction, dense against the `num_features(10)` default:

| | default (sparse) | pinned `l1_reg=0.0` (dense) |
|---|---|---|
| relative MAE | 0.41 | **0.16** |
| Spearman ρ | 0.69 | **0.95** |
| sign agreement | 0.26 | **0.92** |

Cost, for context on the `nsamples` choice: KernelSHAP's runtime is dominated by model
evaluations, `nsamples × background_k` — 20,000 per transaction for `kernel_200`, 50,000
for `kernel_500`. Batched into a single ONNX call across 12 cores these come to roughly
35 ms and 84 ms per transaction, not the minutes a per-evaluation estimate would predict.

## References

- [services/inference/shap_strategies.py](../../services/inference/shap_strategies.py)
- [services/inference/tests/test_shap_strategies.py](../../services/inference/tests/test_shap_strategies.py) — kernel explains all 39 features
- [README.md](../../README.md) — "KernelSHAP configuration is pinned, not defaulted"
