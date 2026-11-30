"""Time-based Analyst Review Queue (protocol Sections 9.3-9.5), Phase 5B-4.

**Online priority queue (Section 9.3, event ordering R4-04).** All times are
``Time`` seconds.

* Period ``[t0, t1]``: the earliest and latest ``Time`` of the evaluated
  partition (passed explicitly, so that leave-out analyses keep the clock).
* Slots ``tau_j = t0 + j * delta`` for ``j = 1, 2, ...`` while ``tau_j <= t1``;
  ``delta = 3600 / c`` seconds. **The first slot is at t0 + delta, not t0.**
* SLA ``S = s * 3600`` seconds. A row with arrival ``a`` is eligible at slot
  ``tau`` iff ``a <= tau`` and ``tau - a <= S`` (both ends inclusive).
* At each slot: (1) admit every arrival with ``a <= tau``; (2) expire every
  unreviewed row with ``tau - a > S``; (3) review the eligible unreviewed row
  ranked first by the Section 9.2 key (score descending, ``Time`` ascending,
  file position ascending). No eligible row: the slot is **idle**, and idle
  capacity is lost, never banked.
* End of period: an unreviewed row is **expired** iff ``a + S < tau_last + delta``
  and **censored** otherwise. Censored rows count as not caught in the primary
  metric. The **drain** sensitivity continues slots ``tau_last + delta, ...``
  with no new arrivals until no eligible row remains.

The simulation (:func:`simulate_queue`) reads scores, times and file positions
only; it never reads a label. Labels enter only in :func:`queue_metrics`. So the
reviewed set cannot depend on labels (Section 12.1, tie-break row).

**Bucketed top-k (Section 9.4).** A secondary cross-check: consecutive,
non-overlapping SLA-length buckets; the top ``floor(c * bucket length)`` rows of
each bucket (Section 9.2 key) are reviewed. Convention fixed here (Phase 5B-4):
with start offset ``o``, bucket edges are ``t0 + o + j * S`` clipped to the
period ``[t0, t1 + 1)`` (half-open, whole seconds); partial buckets at either end
get the prorated capacity ``floor(c * length_seconds / 3600)``.

**Oracle ceiling.** The same simulation with the labels as scores (frauds 1,
others 0): a label-based reference, not a model.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from src.models.ranking_score import ranking_order

NOT_REVIEWED, REVIEWED, EXPIRED, CENSORED = 0, 1, 2, 3


def slot_seconds(capacity_per_hour: int) -> int:
    """Slot spacing ``delta = 3600 / c``; the frozen capacities give whole seconds."""
    delta = 3600 / capacity_per_hour
    if delta != int(delta) or delta <= 0:
        raise ValueError(f"3600 / {capacity_per_hour} is not a positive whole number of seconds.")
    return int(delta)


def _validated(scores, times, positions):
    scores = np.asarray(scores, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    positions = np.asarray(positions)
    if not (scores.ndim == times.ndim == positions.ndim == 1 and len(scores) == len(times) == len(positions)):
        raise ValueError("scores, times and positions must be one-dimensional and of equal length.")
    if not (np.isfinite(scores).all() and np.isfinite(times).all()):
        raise ValueError("scores and times must be finite.")
    if len(np.unique(positions)) != len(positions):
        raise ValueError("File row positions must be unique.")
    return scores, times, positions


def simulate_queue(scores, times, positions, slot_seconds: int, sla_seconds: int, start_time: int,
                   end_time: int, drain: bool = True) -> dict:
    """Run the Section 9.3 online queue. Label-free.

    Returns per-row ``status`` (``REVIEWED`` / ``EXPIRED`` / ``CENSORED``) and
    ``review_time`` (NaN if not reviewed) for the primary period, the slot times
    and their idle flags, and the per-slot number of eligible unreviewed rows
    (after expiry, before selection). With ``drain``, ``drain_review_time``
    holds the review times of rows reviewed only in the drain continuation.
    """
    scores, times, positions = _validated(scores, times, positions)
    if slot_seconds <= 0 or sla_seconds < 0:
        raise ValueError("slot_seconds must be positive and sla_seconds non-negative.")
    if len(times) and (times.min() < start_time or times.max() > end_time):
        raise ValueError("Every arrival must lie in [start_time, end_time].")
    n = len(scores)
    arrival_order = np.lexsort((positions, times))
    slots = np.arange(start_time + slot_seconds, end_time + 1, slot_seconds, dtype=np.int64)
    review_time = np.full(n, np.nan)
    idle = np.zeros(len(slots), dtype=bool)
    heap: list = []
    pointer = 0

    def admit(tau: float) -> None:
        nonlocal pointer
        while pointer < n and times[arrival_order[pointer]] <= tau:
            i = int(arrival_order[pointer])
            heapq.heappush(heap, (-scores[i], times[i], positions[i], i))
            pointer += 1

    def select(tau: float) -> int | None:
        while heap and tau - heap[0][1] > sla_seconds:  # expiry before selection (lazy: only the top matters)
            heapq.heappop(heap)
        if not heap:
            return None
        i = heapq.heappop(heap)[3]
        review_time[i] = tau
        return i

    for j, tau in enumerate(slots):
        admit(tau)
        if select(tau) is None:
            idle[j] = True

    tau_last = int(slots[-1]) if len(slots) else int(start_time)
    reviewed = ~np.isnan(review_time)
    status = np.full(n, NOT_REVIEWED, dtype=np.int8)
    status[reviewed] = REVIEWED
    expired = ~reviewed & (times + sla_seconds < tau_last + slot_seconds)
    status[expired] = EXPIRED
    status[~reviewed & ~expired] = CENSORED

    drain_review_time = np.full(n, np.nan)
    n_drain_slots = 0
    if drain:
        admit(math.inf)  # no new arrivals: only the period's remaining rows
        tau = tau_last
        while True:
            tau += slot_seconds
            i = select(tau)
            if i is None:
                break
            drain_review_time[i] = tau
            n_drain_slots += 1
    return {"status": status, "review_time": review_time, "slots": slots, "idle": idle,
            "eligible_unreviewed": eligible_unreviewed(times, review_time, slots, sla_seconds),
            "tau_last": tau_last, "next_slot_after_period": tau_last + slot_seconds,
            "slot_seconds": int(slot_seconds), "sla_seconds": int(sla_seconds),
            "drain_review_time": drain_review_time, "n_drain_slots": n_drain_slots}


def eligible_unreviewed(times, review_time, slots, sla_seconds: int, mask=None) -> np.ndarray:
    """Rows eligible and still unreviewed at each slot (after expiry, before selection).

    A row counts at slot ``tau`` iff ``tau - S <= a <= tau`` and it was not
    reviewed at an earlier slot. ``mask`` restricts the count (e.g. to frauds).
    """
    times = np.asarray(times, dtype=np.float64)
    review_time = np.asarray(review_time, dtype=np.float64)
    if mask is not None:
        times, review_time = times[mask], review_time[mask]
    slots = np.asarray(slots, dtype=np.float64)
    arrivals = np.sort(times)
    in_window = (np.searchsorted(arrivals, slots, side="right")
                 - np.searchsorted(arrivals, slots - sla_seconds, side="left"))
    done = ~np.isnan(review_time)
    a_done, r_done = times[done], review_time[done]
    reviewed_before = ((a_done[None, :] >= slots[:, None] - sla_seconds) & (a_done[None, :] <= slots[:, None])
                       & (r_done[None, :] < slots[:, None])).sum(axis=1)
    return (in_window - reviewed_before).astype(np.int64)


def _delay_summary(delays_seconds) -> dict:
    d = np.asarray(delays_seconds, dtype=np.float64)
    if d.size == 0:
        return {"n": 0, "mean_minutes": None, "p90_minutes": None, "max_minutes": None}
    return {"n": int(d.size), "mean_minutes": float(d.mean() / 60.0),
            "p90_minutes": float(np.percentile(d, 90) / 60.0), "max_minutes": float(d.max() / 60.0)}


def queue_metrics(sim: dict, positive, times, amounts=None) -> dict:
    """Section 9.3 metrics of one simulation. Labels are used here only, to measure."""
    y = np.asarray(positive, dtype=bool)
    times = np.asarray(times, dtype=np.float64)
    status, review_time = sim["status"], sim["review_time"]
    reviewed = status == REVIEWED
    n_positive, tp, n_reviewed = int(y.sum()), int((reviewed & y).sum()), int(reviewed.sum())
    out = {
        "n_rows": int(len(y)), "n_positive": n_positive,
        "n_slots": int(len(sim["slots"])), "n_reviewed": n_reviewed, "n_idle_slots": int(sim["idle"].sum()),
        "tp": tp, "fp": n_reviewed - tp, "fn": n_positive - tp,
        "recall_within_sla": tp / n_positive if n_positive else math.nan,
        "precision_of_reviewed": tp / n_reviewed if n_reviewed else math.nan,
        "expired": {"rows": int((status == EXPIRED).sum()), "frauds": int(((status == EXPIRED) & y).sum())},
        "censored": {"rows": int((status == CENSORED).sum()), "frauds": int(((status == CENSORED) & y).sum())},
        "detection_delay_reviewed_frauds": _delay_summary(review_time[reviewed & y] - times[reviewed & y]),
        "detection_delay_all_reviewed": _delay_summary(review_time[reviewed] - times[reviewed]),
        "peak_backlog_rows": int(sim["eligible_unreviewed"].max()) if len(sim["slots"]) else 0,
        "peak_backlog_frauds": (int(eligible_unreviewed(times, review_time, sim["slots"], sim["sla_seconds"],
                                                        y).max()) if len(sim["slots"]) else 0),
    }
    if amounts is not None:
        amounts = np.asarray(amounts, dtype=np.float64)
        total = float(amounts[y].sum())
        out["fraud_value_captured"] = float(amounts[reviewed & y].sum()) / total if total > 0 else math.nan
    drained = ~np.isnan(sim["drain_review_time"])
    tp_drain = tp + int((drained & y).sum())
    out["drain_sensitivity"] = {
        "n_drain_slots": int(sim["n_drain_slots"]), "additional_reviewed": int(drained.sum()),
        "additional_tp": int((drained & y).sum()), "tp": tp_drain,
        "recall": tp_drain / n_positive if n_positive else math.nan,
    }
    return out


def run_queue(scores, times, positions, positive, capacity_per_hour: int, sla_hours: float, start_time: int,
              end_time: int, amounts=None) -> dict:
    """Simulate with the frozen capacity / SLA and return the metrics."""
    sim = simulate_queue(scores, times, positions, slot_seconds(capacity_per_hour), int(round(sla_hours * 3600)),
                         start_time, end_time, drain=True)
    return queue_metrics(sim, positive, times, amounts)


def oracle_scores(positive) -> np.ndarray:
    """Labels as scores (frauds 1.0, others 0.0): the label-based queue ceiling, not a model."""
    return np.asarray(positive, dtype=bool).astype(np.float64)


def bucket_edges(start_time: int, end_time: int, bucket_seconds: int, offset_seconds: int) -> np.ndarray:
    """Edges of the half-open buckets over ``[t0, t1 + 1)`` with boundaries at ``t0 + o + j * S``."""
    stop = int(end_time) + 1
    first = int(start_time) + int(offset_seconds) % int(bucket_seconds)
    interior = np.arange(first, stop, int(bucket_seconds), dtype=np.int64)
    interior = interior[(interior > start_time) & (interior < stop)]
    return np.concatenate([[int(start_time)], interior, [stop]]).astype(np.int64)


def bucketed_top_k(scores, times, positions, capacity_per_hour: int, bucket_seconds: int, start_time: int,
                   end_time: int, offset_seconds: int) -> dict:
    """Section 9.4 cross-check: review the top ``floor(c * length / 3600)`` rows of each bucket. Label-free."""
    scores, times, positions = _validated(scores, times, positions)
    edges = bucket_edges(start_time, end_time, bucket_seconds, offset_seconds)
    bucket = np.searchsorted(edges, times, side="right") - 1
    reviewed = np.zeros(len(scores), dtype=bool)
    capacities = []
    for b in range(len(edges) - 1):
        capacity = int(math.floor(capacity_per_hour * (edges[b + 1] - edges[b]) / 3600.0))
        capacities.append(capacity)
        rows = np.flatnonzero(bucket == b)
        if capacity and rows.size:
            order = ranking_order(scores[rows], times[rows], positions[rows])
            reviewed[rows[order[:capacity]]] = True
    return {"reviewed": reviewed, "edges": edges, "capacities": capacities}


def bucketed_metrics(result: dict, positive) -> dict:
    y = np.asarray(positive, dtype=bool)
    reviewed = result["reviewed"]
    tp, n_reviewed, n_positive = int((reviewed & y).sum()), int(reviewed.sum()), int(y.sum())
    return {"n_buckets": len(result["capacities"]), "bucket_capacities": result["capacities"],
            "total_capacity": int(sum(result["capacities"])), "n_reviewed": n_reviewed, "tp": tp,
            "recall": tp / n_positive if n_positive else math.nan,
            "precision_of_reviewed": tp / n_reviewed if n_reviewed else math.nan}
