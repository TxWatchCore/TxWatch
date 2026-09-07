# ADR-0011: Keep `feature_sampled` in the suite as a measured negative result

- **Status:** Accepted
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

`feature_sampled` was included on an intuition that reads as obviously correct: the sidecar
ships only the top-k reason codes, so a strategy that computes only the top 20 features
should be substantially cheaper than one computing all 39.

It measured no faster than exact TreeSHAP. The natural readings were that the
implementation was defective, or that the strategy needed tuning, or that it should be
dropped from the suite as a failed idea.

## Decision

Profile it to the point of explanation, then **keep it** — not as a candidate strategy, but
as the measured demonstration of a general point that the rest of the suite depends on:
*reducing what an explanation reports buys nothing unless it also reduces what the explainer
computes.*

## Consequences

- The suite contains a strategy nobody should deploy, which needs explaining to any reader
  who assumes every row is a recommendation. That explanation is the value.
- The finding generalises to the reduced-background strategies and is what makes them the
  interesting ones: `reduced_tree_*` is fast because it changes an *input* to the
  computation (background rows), not its reporting.
- It also disposed of a phantom. `feature_sampled` appeared to have a bad p99 tail, and
  that tail turned out to be a property of the old no-warmup harness rather than of the
  strategy — which fed directly into
  [ADR-0009](0009-experimental-design-lives-in-the-harness-defaults.md).

## Evidence

**The cost is structural, not an implementation defect.** Top-k is a reporting reduction
applied to a finished explanation: `compute` runs the full interventional TreeSHAP and then
overwrites the non-top-k entries with zero. The two strategies construct bit-identical
explainers and produce bit-identical values before masking. Interventional TreeSHAP's cost
is driven by trees, leaves, depth and background rows, computed for all features in a
single C pass; the number of features subsequently *reported* is not an input to it.

- Latency is **flat in `top_k`**: 60.4 ms at `top_k=1` versus 64.2 ms at `top_k=39` — noise.
- Latency is **linear in background rows**: 1.9 ms at 25 rows rising to 60.4 ms at 1000,
  roughly 60 µs per row.

**The apparent p99 tail is not a property of the strategy either.** In a strictly
interleaved paired A/B against `exact_tree`, the per-call difference is +0.29% (Wilcoxon
*p* = 0.149), tail excursions coincide between the two strategies 7× more often than
chance, and zero garbage collections occur inside the timed window. The tail was machine
noise, which the old no-warmup harness attributed to whichever strategy happened to be
running during it.

**One real inefficiency did fall out of the profiling, and is fixed.** Ranking features for
top-k selection used the 1000-row interventional explainer, costing 6.3 s of construction.
Ranking needs no background, so it now uses the path-dependent explainer: 0.39 s, a
bit-identical top-20 set, and no effect on any attribution.

A caveat for reading its fidelity row: `feature_sampled` looks competitive on relative MAE
(0.140) precisely because it reproduces exact magnitudes on the 20 features it keeps. It
zeroes the other 19, which is why its sign agreement is 0.516 — close to the 20/39 ceiling
that zeroing implies.

## References

- [services/inference/shap_strategies.py](../../services/inference/shap_strategies.py)
- [README.md](../../README.md) — "`feature_sampled` cannot be faster, and now we know why"
