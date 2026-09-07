# ADR-0010: Fidelity aggregates over transactions, not over measurements

- **Status:** Accepted
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

The benchmark runs five reps, so a five-rep run explains each transaction five times. For
latency that is exactly what is wanted: five reps give five independent timing samples,
and pooling them is how the percentile bootstrap gets its resolution.

Fidelity is not like that. Every strategy in the suite is **deterministic** — the same
transaction, the same background rows and the same seed produce a bit-identical attribution
vector on every rep. The five measurements of one transaction's relative MAE are one
number recorded five times.

Feeding them to a bootstrap as five independent observations is not a small
mis-specification. It inflates the apparent sample size by the rep count, so every
confidence interval narrows by roughly √5 ≈ 2.24× — and it narrows *silently*, because
nothing about the output looks wrong. The point estimates are correct. Only the intervals
lie, and they lie in the direction that makes the results look stronger.

## Decision

`build_results.py` **collapses repeated measurements of a transaction to a single value
before any fidelity aggregation**, so the bootstrap resamples transactions rather than
measurements. The unit of observation for fidelity is the transaction; for latency it
remains the measurement.

This is enforced by test, not just implemented: the results-builder suite asserts that
repeated measurements of one transaction collapse to one value, so rep count cannot narrow
a fidelity interval.

## Consequences

- **Every published fidelity interval is about 2.25× wider than the naive computation, and
  no point estimate moved.** That is the signature of a corrected variance calculation
  rather than a corrected measurement, and it is worth stating in exactly those terms: the
  earlier intervals were wrong, the earlier centres were right.
- Fidelity precision now scales with the number of *transactions* explained, not the number
  of reps. Buying tighter fidelity intervals means explaining more transactions; adding
  reps does nothing for them. Reps remain valuable for latency (see
  [ADR-0009](0009-experimental-design-lives-in-the-harness-defaults.md)).
- The n=50 pilot's fidelity numbers are therefore directly comparable with the full run's,
  and they agree to within 0.004 relative MAE — a consistency check that would have been
  meaningless under measurement-level pooling.
- Two different aggregation units coexist in one results builder, which is a genuine
  complexity cost. It is confined to `collapse_to_transactions` and the fidelity path.

## References

- [analysis/build_results.py](../../analysis/build_results.py) — `collapse_to_transactions`, `fidelity_table`
- [analysis/tests/test_build_results.py](../../analysis/tests/test_build_results.py)
- [README.md](../../README.md) — "Two things it refuses to do"
