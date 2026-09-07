# ADR-0009: The experimental design lives in the harness defaults, so a run is comparable by default

- **Status:** Accepted
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

A latency benchmark has a handful of well-known confounds — cold caches, execution order,
thermal drift, a busy machine — and each has a well-known remedy. The remedies are usually
documented as advice: warm up first, randomise the order, run on an idle box.

Advice fails in a specific way. The run that gets published is the one someone launched at
11pm the night before a deadline, and it is exactly the run where the flags were omitted.
If comparability depends on invoking the harness carefully, the least careful invocation
produces the numbers that reach the paper.

## Decision

Every element of the design is the **default**, not a flag, and each records the evidence
for its own claim:

- **Fixed warmup, flagged rather than dropped.** 50 warmup transactions per strategy per
  rep, recorded as ordinary rows with `warmup=true`. The count does **not** shrink for
  strategies capped to fewer timed transactions (`kernel_*` runs 20 timed by default),
  because warmup that varied per strategy would reintroduce the very difference in cache
  warming it exists to remove. The analysis step fails a run whose blocks do not each hold
  exactly the declared count, so the exclusion is auditable rather than silent.
- **Five reps, order shuffled per rep** by a seeded RNG (`--order-seed`, default 7,
  recorded along with the realised order for every rep). Without the shuffle, whichever
  strategy runs first absorbs every cold-start cost and whichever runs last absorbs any
  thermal drift, and neither effect can be told apart from the strategy itself.
- **Per-block timestamps.** Every (rep, strategy) block records wall-clock start,
  monotonic start/end, duration, load average at both boundaries, and a thermal sample —
  so a throttle beginning part way through a run is visible as the block where it appears
  rather than as an unexplained slow tail.
- **Measurement conditions are checked, not asserted.** Before timing anything, the
  harness verifies the machine is on mains power, out of low-power mode, not throttling,
  and otherwise idle (1-minute load average ≤ 0.25 × logical CPUs), and records each
  observation next to the claim. A failed check **aborts** the run. `--allow-degraded`
  proceeds and records both the failure and the waiver, so a manifest can never quietly
  claim conditions the machine did not meet.

## Consequences

- The careless invocation is the correct one. Getting a non-comparable run requires
  explicitly passing a waiver flag, which then appears in the manifest and in the run id.
- **The per-rep shuffle earned its cost immediately.** In the full run, every strategy's
  p50 was roughly 30% higher in reps 0–1 than in reps 2–4: `exact_tree` measured 82.5,
  83.9, 69.2, 62.0, 67.3 ms by rep, and `kernel_500` measured 137, 139, 92, 81, 84 ms. The
  drift is uniform across strategies and aligned by *rep* rather than by strategy. Under a
  fixed order, whichever strategies sat early would have absorbed the whole 30% and it
  would have been indistinguishable from those strategies being slower. This is also why
  the analysis reports per-rep percentiles alongside pooled intervals.
- Degraded runs are usable for what machine load does not affect. The published full run
  carries a `_degraded` suffix and its latency column is explicitly not publishable, but
  its fidelity numbers are unaffected by machine load — they depend only on sample size —
  and are stable against the n=50 pilot to within 0.004 relative MAE.
- Runs cost more wall-clock than strictly necessary: 50 warmup transactions for a strategy
  that then times 20. That is the deliberate trade.
- Measurement is cheap enough that this is affordable. The full 5 reps × (50 warmup + 100
  timed) across all eight configurations is about **3.3 minutes**, not the overnight job an
  early per-model-evaluation estimate predicted.

## References

- [services/inference/benchmark.py](../../services/inference/benchmark.py)
- [services/inference/tests/test_benchmark_output.py](../../services/inference/tests/test_benchmark_output.py)
- [README.md](../../README.md) — "The experimental design sits in the defaults", "Runtime budget"
