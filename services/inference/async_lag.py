"""Dispatch-to-completion lag recording for deferred SHAP explanations.

async_posthoc's whole argument is that it keeps SHAP off the hot path. Its cost
is that the explanation is not in the response, and "it arrives shortly after"
stays an unsupported claim until the interval is measured. So every deferred
computation records four things: when it was enqueued, when the task actually
started, when it finished, and how many explanations were already in flight at
the moment it was enqueued.

The interval starts at enqueue, which happens a fraction of a millisecond
*before* the response is serialised and written. Lag measured from there is
therefore an upper bound on "how long after the response the explanation was
available" — the conservative direction for a claim.

Kept out of main.py so it can be tested without a server. The dispatch path is
deliberately cheap: one timestamp, one lock, two integer bumps.
"""
import threading
import time
from dataclasses import dataclass


@dataclass
class Dispatch:
    """A deferred explanation in flight. Returned at enqueue, closed at completion."""

    seq: int
    transaction_id: str
    dispatch_ns: int
    inflight_at_dispatch: int
    task_start_ns: int | None = None
    worker: str | None = None


class AsyncLagRecorder:
    """Bounded in-memory log of deferred-explanation lag.

    Thread-safe: a background task declared `def` rather than `async def` runs in
    the threadpool, so completions can land on several threads at once while the
    event loop is dispatching more.
    """

    def __init__(self, capacity: int = 20000):
        self._lock = threading.Lock()
        self._records: list[dict] = []
        self._capacity = capacity
        self._seq = 0
        self._inflight = 0
        self._dispatched = 0
        self._completed = 0
        self._failed = 0
        # Records lost to the capacity bound. A measurement that silently
        # disappears is worse than one that is missing loudly.
        self._dropped = 0

    # ── Hot path ─────────────────────────────────────────────────────────────
    def dispatch(self, transaction_id: str) -> Dispatch:
        """Record the enqueue instant. Call immediately before handing off the task.

        `inflight_at_dispatch` counts this dispatch, so the first outstanding
        explanation reads 1, not 0 — it is the queue depth including the arrival.
        """
        now = time.perf_counter_ns()
        with self._lock:
            self._seq += 1
            self._inflight += 1
            self._dispatched += 1
            return Dispatch(
                seq=self._seq,
                transaction_id=transaction_id,
                dispatch_ns=now,
                inflight_at_dispatch=self._inflight,
            )

    def started(self, dispatch: Dispatch) -> None:
        """Record that the deferred task began executing, and on which worker.

        The gap between this and dispatch_ns is queueing; the gap between this
        and completion is computation. Keeping them apart is what distinguishes
        "SHAP is slow" from "the task waited behind other work".
        """
        dispatch.task_start_ns = time.perf_counter_ns()
        dispatch.worker = threading.current_thread().name

    def complete(self, dispatch: Dispatch, error: str | None = None) -> dict:
        """Close out a dispatch and append its record."""
        completion_ns = time.perf_counter_ns()
        record = {
            "seq": dispatch.seq,
            "transaction_id": dispatch.transaction_id,
            "dispatch_ns": dispatch.dispatch_ns,
            "task_start_ns": dispatch.task_start_ns,
            "completion_ns": completion_ns,
            "lag_ns": completion_ns - dispatch.dispatch_ns,
            "dispatch_wait_ns": (dispatch.task_start_ns - dispatch.dispatch_ns
                                 if dispatch.task_start_ns is not None else None),
            "deferred_compute_ns": (completion_ns - dispatch.task_start_ns
                                    if dispatch.task_start_ns is not None else None),
            "inflight_at_dispatch": dispatch.inflight_at_dispatch,
            "worker": dispatch.worker,
            "error": error,
        }
        with self._lock:
            self._inflight -= 1
            self._completed += 1
            if error:
                self._failed += 1
            if len(self._records) >= self._capacity:
                self._records.pop(0)
                self._dropped += 1
            self._records.append(record)
        return record

    # ── Readout ──────────────────────────────────────────────────────────────
    def counters(self) -> dict:
        with self._lock:
            return {
                "dispatched": self._dispatched,
                "completed": self._completed,
                "failed": self._failed,
                "inflight": self._inflight,
                "buffered": len(self._records),
                "dropped": self._dropped,
                "capacity": self._capacity,
            }

    def snapshot(self, drain: bool = False) -> dict:
        """Buffered records plus the counters, optionally clearing the buffer.

        Draining lets a long measurement run collect in chunks without the
        capacity bound dropping anything.
        """
        with self._lock:
            records = list(self._records)
            if drain:
                self._records = []
            counters = {
                "dispatched": self._dispatched,
                "completed": self._completed,
                "failed": self._failed,
                "inflight": self._inflight,
                "buffered": len(self._records),
                "dropped": self._dropped,
                "capacity": self._capacity,
            }
        return {"counters": counters, "records": records}
