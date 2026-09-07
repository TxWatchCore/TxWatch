# ADR-0003: Two decision tiers at 0.50 and 0.90, held in the inference sidecar for now

- **Status:** Accepted; the *location* is provisional (see Consequences)
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

A fraud model's score has to become an action. The single-threshold framing — block above
*t*, approve below — forces one cutoff to serve two incompatible purposes: it must be high
enough that an automatic block is defensible, and low enough that fraud is not waved
through. At 3.5% prevalence no single value does both. v1 and v2 were thresholded this way
at 0.83.

The operational reality is that a middle band exists. A transaction scoring 0.7 is not
confidently fraud and not confidently legitimate; it is worth a human's time.

## Decision

Two tiers, both in the sidecar:

- **BLOCK** at `THRESHOLD = 0.90` — refuse automatically. Tuned toward precision: 71%
  precision on the held-out split, so an automatic refusal is defensible.
- **FLAG** at `FLAG_THRESHOLD = 0.50` — route to human review.
- **APPROVE** below 0.50.

Both boundaries are pinned by test at exactly 0.50 and 0.90, inclusive at the lower edge
of the higher tier, with monotonicity asserted across the range.

## Consequences

- **Recall at the BLOCK threshold understates the system, and must not be quoted alone.**
  v3's recall at 0.90 is 0.347, but that counts only automatic refusals. The number that
  describes what the system does about fraud is the FLAG-tier capture rate.
- The review queue is a real cost that the capture rate hides, so `evaluate.py` reports
  both (see Evidence). A capture rate quoted without its review volume is the same species
  of half-truth as ROC-AUC at this prevalence.
- v1 and v2 predate the tiering. They were thresholded as single-cutoff blockers at 0.83,
  so their FLAG-tier numbers are retrospective — what those models *would* have captured
  under v3's tiering, not how they ran. `evaluate.py` prints that caveat.
- **Location is provisional.** Threshold policy belongs in `services/decision/`, which is
  scaffolded for exactly this extraction. It sits in the inference sidecar because that is
  where the score is produced and the service layer was built inference-first. Until the
  extraction happens, the sidecar is doing two jobs, and `FLAG_THRESHOLD` is duplicated in
  `ml/training/evaluate.py` — the two must be kept in step by hand.

## Evidence

v3 on the held-out split (118,108 rows), from `python ml/training/evaluate.py`:

| Tier | Threshold | Precision | Recall / capture | Volume |
|---|---|---|---|---|
| BLOCK | 0.90 | 0.7072 | 0.3465 | — |
| FLAG (any intervention) | 0.50 | 0.1940 | **0.8294** | 14.96% — 17,670 of 118,108 |

So 83% of true fraud receives either review or a block, against the 34.7% that reads off
the BLOCK tier alone — at the cost of a queue holding roughly one transaction in seven.

## References

- [services/inference/main.py](../../services/inference/main.py) — `THRESHOLD`, `FLAG_THRESHOLD`, `classify`
- [ml/training/evaluate.py](../../ml/training/evaluate.py) — `FLAG_THRESHOLD`, mirrored
- [services/inference/tests/test_decision_policy.py](../../services/inference/tests/test_decision_policy.py)
- [README.md](../../README.md) — "Operating threshold", "Services"
