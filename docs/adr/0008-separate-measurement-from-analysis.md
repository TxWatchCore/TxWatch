# ADR-0008: Measurement, analysis and publication are three separate programs; results are regenerated, never committed

- **Status:** Accepted
- **Anchored at:** `39126f3` (2026-09-03) — "Split the SHAP benchmark into a raw recorder
  and an analysis step"
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

The original benchmark measured and aggregated in one pass, printing medians. That design
has two failures that only become visible when someone asks a question of the data.

The first is that every aggregation choice is baked in at measurement time. Wanting p99
instead of p50, or the warmup cut differently, or drift across the execution order, means
re-running the experiment — and a re-run is a different machine state, so the new question
cannot be answered about the *old* data at all. Several early runs kept no per-transaction
records and are therefore permanently unanswerable: they can only be re-measured.

The second is that a printed median is unauditable. There is no way to check afterwards
whether warmup was excluded, how many error rows were dropped, or which transactions
contributed.

## Decision

Three programs, with a one-way flow and no aggregation allowed upstream:

1. **[benchmark.py](../../services/inference/benchmark.py) measures and records; it
   computes nothing.** Each timed transaction becomes one row in `records.parquet` —
   strategy, rep, position in execution order, transaction id, monotonic start/end,
   latency, warmup flag, model score, full SHAP vector. Everything that could move the
   numbers goes into `manifest.json` beside it: resolved strategy configs read off the
   live objects (including the digest of the background rows each actually drew), seeds,
   warmup count, execution order, dataset and artifact SHA-256 hashes, git commit with a
   `dirty` flag, library versions, hardware, load average, power state.
2. **[analyze_benchmark.py](../../services/inference/analyze_benchmark.py)** is the only
   place aggregates may appear. It loads a recorded run, cross-checks the raw file against
   its manifest, and reports the record inventory — so a run can be re-analysed at
   different percentiles without re-measuring.
3. **[analysis/build_results.py](../../analysis/build_results.py)** is the publication
   step, and the reason no number in the write-up is typed by hand. It writes `results/`:
   per-strategy p50/p95/p99 with seeded percentile-bootstrap intervals, a per-rep
   stability table, fidelity joined per transaction on `TransactionID`, a record inventory
   stating how many warmup and error rows were dropped, a machine-readable `summary.json`
   carrying every number with its provenance, and tidy CSVs as figure inputs.

**`results/` is gitignored.** Every file names the runs, commit and bootstrap seed it came
from, and a committed table would outlive the run it was computed from with no way to tell.
Published numbers come from a fresh regeneration, never from a copy in git.

`build_results.py` refuses two things rather than producing a number: fidelity for a run
that does not declare its output space (`--allow-no-fidelity` is the recorded waiver), and
— see [ADR-0010](0010-aggregate-fidelity-over-transactions.md) — treating repeated
measurements of one transaction as independent observations.

## Consequences

- The harness cannot quietly bake in an averaging choice, because it never averages.
- Recorded runs are re-analysable indefinitely. New questions can be asked of old data,
  which is the property the original design lacked.
- The raw file references transactions by `TransactionID` and stores only model outputs,
  so it is a log of the experiment rather than a copy of un-redistributable IEEE-CIS rows.
  This is what lets the design coexist with [ADR-0004](0004-raw-data-and-background-set-stay-out-of-the-repository.md).
- Publishing takes an extra deliberate step, and `results/` is absent on a fresh clone.
  Anyone reproducing must run `python analysis/build_results.py`.
- With no arguments it pools every complete run it finds, which makes tail percentiles
  estimable across identical configurations but mixes machine states when runs differ.
  **A published latency table must name the single run it came from.** The per-rep
  stability table is keyed by `(run, rep)` so mixing shows up as extra rows rather than a
  silently widened interval.
- Tables quoted in the README are snapshots for the reader and are labelled as such, with
  their source run id attached. Nothing downstream may hand-copy from them.

## References

- [README.md](../../README.md) — "SHAP explainability benchmark"
- [.gitignore](../../.gitignore) — `results/`, `docs/benchmark_runs/`
- [analysis/tests/test_build_results.py](../../analysis/tests/test_build_results.py)
- [services/inference/tests/test_benchmark_output.py](../../services/inference/tests/test_benchmark_output.py)
