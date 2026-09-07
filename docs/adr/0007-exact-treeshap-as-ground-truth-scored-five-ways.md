# ADR-0007: Exact TreeSHAP is the ground truth, cached by model hash, and every approximation is scored five ways

- **Status:** Accepted
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

Comparing approximate explanations needs a reference, and for a tree model there is an
unusually strong one available: exact TreeSHAP does not *estimate* the Shapley values, it
**is** them. That makes it a true ground truth rather than a better-resourced competitor,
which is what licenses calling the other strategies' deviations "error".

Two problems follow. First, computing it repeatedly is the most expensive thing in the
benchmark (~72 ms per transaction), and it is recomputed identically for every strategy
being scored. Second, "how good is this explanation?" has no single answer — an
approximation can reproduce magnitudes while scrambling ranks, or preserve the top-5 set
while getting every magnitude wrong. A single scalar picks one of those failure modes to
care about and hides the rest.

## Decision

**Ground truth**: exact TreeSHAP, cached per transaction keyed by
`(model SHA-256, tx_id)`. Keying on the model hash rather than a version string means
retraining produces a cache **miss** rather than silently redefining what "exact" refers
to.

**Five metrics**, because the question has more than one answer:

| Metric | What it answers |
|---|---|
| MAE | Mean absolute deviation per feature, in log-odds. Interpretable only alongside its units. |
| **Relative MAE** | MAE over the mean absolute exact attribution for that transaction. Unitless, so it compares across transactions whose explanations differ in overall scale. The headline metric. |
| Top-5 overlap | How many of exact's five strongest features the approximation also ranks top-five, over 5. Matches what the sidecar actually ships. |
| Spearman ρ over \|values\| | Rank correlation of attribution **magnitudes**, deliberately unsigned: operationally, importance means how strongly a feature moved the decision. Direction is checked separately. |
| Sign agreement | Fraction of matching directions, restricted to features whose exact attribution exceeds 1% of that transaction's mean absolute attribution. |

Each returns `None` rather than a misleading number where it is undefined: relative MAE
against an all-zero explanation, Spearman over a constant magnitude vector, sign agreement
when nothing clears epsilon.

## Consequences

- **The metrics can disagree, and that disagreement is a result rather than a defect.**
  `reduced_tree_50` is 2.61× worse than `reduced_tree_200` on relative MAE while retaining
  91.5% of its top-5 overlap, 95.0% of its Spearman correlation and 97.8% of its sign
  agreement, at a quarter of the latency. Magnitude error is the metric a small background
  punishes most and the one that matters least for shipping five ranked reason codes. A
  conclusion drawn from MAE alone understates `reduced_tree_50` substantially — which is
  the argument for reporting five metrics rather than one.
- The epsilon restriction on sign agreement is load-bearing. Unrestricted, the metric is
  dominated by near-zero features whose sign is numerical noise, penalising good
  approximations for coin-flipping on attributions that round to nothing. The test suite
  pins a case that scores 0.5 without the restriction.
- Retraining invalidates the cache loudly. The cost is recomputation; the benefit is that
  a stale "exact" reference can never be compared against a new model's approximations.
- `async_posthoc`'s hot path scores relative MAE 1.0, and that is correct — it explains
  nothing. Its deferred computation scores separately, and well (see
  [ADR-0012](0012-deferred-shap-dispatch-runs-on-the-event-loop.md)).

## References

- [services/inference/fidelity.py](../../services/inference/fidelity.py)
- [services/inference/exact_cache.py](../../services/inference/exact_cache.py)
- [services/inference/tests/test_fidelity.py](../../services/inference/tests/test_fidelity.py)
- [README.md](../../README.md) — "Fidelity metrics"
