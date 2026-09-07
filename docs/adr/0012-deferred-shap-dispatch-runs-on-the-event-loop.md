# ADR-0012: `async_posthoc` defers SHAP onto the event loop, and its lag is measured rather than assumed

- **Status:** Accepted for the measured claim; **the dispatch target is provisional** — the
  threadpool alternative is unmeasured
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

`async_posthoc` exists to take SHAP off the response path: score, respond, compute the
explanation afterwards. Its hot path measures 0.008 ms, which makes it the fastest strategy
in the suite by three orders of magnitude — and that number is close to meaningless on its
own, because the explanation is not in the response. The strategy is only usable if the
explanation arrives *soon*, and "it arrives shortly after" is an unsupported claim until
the interval is measured.

That interval is a property of the serving framework, not of SHAP, so it cannot be inferred
from the benchmark's per-strategy timings.

## Decision

**Measure the dispatch-to-completion interval directly in the sidecar.** Every deferred
computation records four things: the enqueue instant, the task-start instant, the completion
instant, and the number of explanations already in flight at enqueue. The log is bounded,
counts its own dropped records, and is exposed at `GET /shap_lag`.

The interval is timed from **enqueue**, which happens a fraction of a millisecond *before*
the response is serialised and written. Lag measured from there is therefore an **upper
bound** on "how long after the response was the explanation available" — the conservative
direction for a claim.

Separating queueing (enqueue → task start) from computation (task start → completion) is
what distinguishes "SHAP is slow" from "the task waited behind other work".

The deferred task is declared `async def`, so it runs on the event loop rather than in the
threadpool.

## Consequences

- The claim `async_posthoc` supports is stated precisely: **"the explanation is available
  about 8 ms after the response, 10 ms at p95"**, as an upper bound. Almost all of it is
  computation, not queueing.
- Scored against exact TreeSHAP, the deferred computation is a real explanation, not a
  degraded one: relative MAE 0.116, top-5 overlap 0.92, Spearman 0.953, sign agreement
  0.943 over the same 50 transactions — statistically indistinguishable from
  `reduced_tree_100`, as it should be, since both explain against a 100-row background.
  The strategy's benchmark row of relative MAE 1.0 describes its *hot path*, which returns
  zeros by design.
- **The instrumentation undercut the strategy's headline claim, and this is the important
  consequence.** Because `/infer` and the deferred task are both `async def` doing blocking
  CPU work, everything serialises on the one event loop: `inflight_at_dispatch` never
  exceeded 1 even with 8 requests held open. The deferred SHAP is off the *reported*
  response latency (`shap_ms` 0.0, server-side `total_ms` ~0.05 ms) but still on the
  service's critical path — the next request waits for the previous transaction's
  explanation. Client-visible round trip was 7.8 ms at concurrency 1 and 62.4 ms at
  concurrency 8, i.e. 8× the same ~7.7 ms service time, with throughput pinned near
  130 req/s either way.
- So `async_posthoc` moves cost off the measured number without removing it from the
  system. Any claim that it "keeps SHAP off the hot path" is true at concurrency 1 and
  progressively false above it, and must be stated with its concurrency level attached.

## Open question

Running the deferred work in the threadpool — a sync `def` task, which FastAPI dispatches
to anyio's threadpool rather than the loop — is the obvious next comparison and **is not
yet measured**. It would change the p99 curve substantially, and in a direction the current
data cannot predict: the loop no longer blocks, but the deferred work then competes for
cores with scoring, and anyio's default pool is far wider than one worker.

Note for readers of the code: [async_lag.py](../../services/inference/async_lag.py)'s
module docstring describes the threadpool variant and its thread-safety rationale. That is
written **ahead** of this comparison, not as a description of what
[main.py](../../services/inference/main.py) currently does. The locking is correct either
way; the stated reason for it applies only to the variant not yet built.

Until that is measured, this ADR's dispatch choice should be read as provisional, and any
concurrency result quoted from the current design must name the worker model it was
measured under.

## References

- [services/inference/async_lag.py](../../services/inference/async_lag.py)
- [services/inference/main.py](../../services/inference/main.py) — `_async_shap_background`, `/shap_lag`
- [services/inference/scripts/measure_async_lag.py](../../services/inference/scripts/measure_async_lag.py)
- [services/inference/tests/test_async_lag.py](../../services/inference/tests/test_async_lag.py)
- [README.md](../../README.md) — "When does an `async_posthoc` explanation actually arrive?"
