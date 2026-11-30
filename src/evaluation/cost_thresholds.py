"""Per-scenario cost thresholds (protocol Sections 6.6, 8.2, 8.4), Phase 5B-4.

Every quantity here combines model scores with an **assumed** review-cost
ratio R [H]; the outputs are simulated outcomes, never business results.

Cost model (Section 8.2; c_r = 1 review unit, R = L / c_r):

* primary (review cost): ``cost = alerts + R * FN`` (every alert costs one
  review, fraud or not). Bayes threshold on calibrated p: ``p* = 1 / R``.
  Break-even of an operating point: ``R = alerts / TP = 1 / precision``.
* classical FP/FN (appendix only): ``cost = FP + R * FN``. Bayes threshold
  ``1 / (1 + R)``; break-even ``R = FP / TP``.

**Empirical cost-minimizing threshold (owner decision D3, 2026-12-01).**

* Candidates: every unique score on the selection rows, plus a "review none"
  option (no alert). Rule: inclusive, a row is alerted iff ``score >= t``.
* Exact float64 comparison of costs. **Cost ties go to the higher threshold**
  (fewer alerts); "review none" is the highest.
* Thresholds are on the ``decision_function`` scale (Addendum C5).
* With integer replicate weights (bootstrap), counts are weighted; rows with
  weight 0 are not candidates (they could never change the choice).

Labels are read only to count TP / FN on the rows passed in; the selected
threshold depends on the selection rows alone.
"""

from __future__ import annotations

import math

import numpy as np

from src.models.ranking_score import calibrated_logits

PRIMARY, CLASSICAL = "review_cost", "classical_fp_fn"


def logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


def bayes_logit_threshold(r: float, formulation: str = PRIMARY) -> float:
    """Calibrated-logit cut-off of the Bayes rule: ``logit(1/R)`` (primary) or ``logit(1/(1+R))`` (classical)."""
    return logit(1.0 / r) if formulation == PRIMARY else logit(1.0 / (1.0 + r))


def operating_curve(positive, scores, weights=None) -> dict:
    """Alerts and TP at every candidate threshold, descending, starting with "review none".

    ``thresholds[0]`` is ``None`` (review none: 0 alerts). Entry ``i > 0`` is the
    i-th largest unique score ``t``; its counts are the (weighted) rows with
    ``score >= t``.
    """
    y = np.asarray(positive, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    w = np.ones(len(s)) if weights is None else np.asarray(weights, dtype=np.float64)
    if not (y.shape == s.shape == w.shape and s.ndim == 1):
        raise ValueError("positive, scores and weights must be one-dimensional and of equal length.")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite.")
    keep = w > 0
    y, s, w = y[keep], s[keep], w[keep]
    order = np.argsort(-s, kind="stable")
    s_sorted, w_sorted, y_sorted = s[order], w[order], y[order]
    ends = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True]) if s.size else np.array([], dtype=int)
    alerts = np.r_[0.0, np.cumsum(w_sorted)[ends]]
    tp = np.r_[0.0, np.cumsum(w_sorted * y_sorted)[ends]]
    return {"thresholds": [None] + s_sorted[ends].tolist(), "threshold_values": s_sorted[ends],
            "alerts": alerts, "tp": tp, "n_positive": float(w[y].sum()), "n_rows": float(w.sum())}


def curve_costs(curve: dict, r: float, formulation: str = PRIMARY) -> np.ndarray:
    fn = curve["n_positive"] - curve["tp"]
    reviewed = curve["alerts"] if formulation == PRIMARY else curve["alerts"] - curve["tp"]
    return reviewed + r * fn


def select_cost_threshold(positive, scores, r: float, formulation: str = PRIMARY, weights=None,
                          curve: dict | None = None) -> dict:
    """D3 rule: minimum cost over the unique scores and "review none"; ties to the higher threshold."""
    curve = operating_curve(positive, scores, weights) if curve is None else curve
    costs = curve_costs(curve, r, formulation)
    best = float(costs.min())
    tied = np.flatnonzero(costs == best)
    index = int(tied[0])  # candidates are in descending threshold order: the first is the highest
    return {"threshold": curve["thresholds"][index], "review_none": index == 0, "index": index,
            "cost": best, "n_tied_minimum_cost_candidates": int(tied.size),
            "alerts": float(curve["alerts"][index]), "tp": float(curve["tp"][index])}


def alerted(scores, threshold) -> np.ndarray:
    """Inclusive rule; ``None`` means review none."""
    s = np.asarray(scores, dtype=np.float64)
    return np.zeros(len(s), dtype=bool) if threshold is None else s >= threshold


def counts_at(positive, alert_mask, weights=None) -> dict:
    y = np.asarray(positive, dtype=bool)
    a = np.asarray(alert_mask, dtype=bool)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    alerts, tp, n_positive = float(w[a].sum()), float(w[a & y].sum()), float(w[y].sum())
    return {"alerts": alerts, "tp": tp, "fp": alerts - tp, "fn": n_positive - tp, "n_positive": n_positive}


def _ratio(numerator: float, denominator: float):
    return None if denominator == 0 else numerator / denominator


def operating_point(positive, alert_mask, r_grid, duration_hours: float, weights=None) -> dict:
    """Counts, rates and the costs over the R grid at one alert set. Simulated outcome when R is assumed."""
    c = counts_at(positive, alert_mask, weights)
    alerts, tp, fp, fn, n_positive = c["alerts"], c["tp"], c["fp"], c["fn"], c["n_positive"]
    oracle_tp = min(alerts, n_positive)
    return {
        "alerts": int(alerts), "tp": int(tp), "fp": int(fp), "fn": int(fn), "n_positive": int(n_positive),
        "precision": _ratio(tp, alerts), "recall": _ratio(tp, n_positive),
        "alerts_per_hour": alerts / duration_hours,
        "break_even_R": _ratio(alerts, tp),
        "classical_break_even_R": _ratio(fp, tp),
        "by_R": [{"R": float(r),
                  "cost_in_review_units": alerts + r * fn,
                  "cost_per_hour_in_review_units": (alerts + r * fn) / duration_hours,
                  "no_review_cost_per_hour": r * n_positive / duration_hours,
                  "oracle_cost_per_hour_same_alerts": (alerts + r * (n_positive - oracle_tp)) / duration_hours}
                 for r in r_grid],
    }


def bayes_alert_mask(scores, A: float, B: float, r: float, formulation: str = PRIMARY) -> np.ndarray:
    """Bayes rule on calibrated p (inclusive): ``z = A*s + B >= logit(1/R)`` (or ``1/(1+R)``)."""
    return calibrated_logits(scores, A, B) >= bayes_logit_threshold(r, formulation)


def per_r_thresholds(positive, scores, calibrator: dict | None, r_grid, duration_hours: float,
                     formulation: str = PRIMARY) -> list[dict]:
    """Bayes and empirical cost-minimizing thresholds for every R on one partition (Section 6.6)."""
    curve = operating_curve(positive, scores)
    rows = []
    for r in r_grid:
        chosen = select_cost_threshold(positive, scores, r, formulation, curve=curve)
        empirical = operating_point(positive, alerted(scores, chosen["threshold"]), [r], duration_hours)
        row = {"R": float(r), "formulation": formulation,
               "empirical_cost_minimizing": {
                   "threshold_decision_function": chosen["threshold"], "review_none": chosen["review_none"],
                   "n_tied_minimum_cost_candidates": chosen["n_tied_minimum_cost_candidates"],
                   "minimum_cost_in_review_units": chosen["cost"],
                   **{k: v for k, v in empirical.items() if k != "by_R"},
                   "cost_per_hour_in_review_units": chosen["cost"] / duration_hours}}
        if formulation == PRIMARY:
            row["empirical_cost_minimizing"]["oracle_cost_per_hour_same_alerts"] = (
                empirical["by_R"][0]["oracle_cost_per_hour_same_alerts"])
        if calibrator is not None and chosen["threshold"] is not None:
            z = calibrated_logits(np.array([chosen["threshold"]]), calibrator["A"], calibrator["B"])[0]
            row["empirical_cost_minimizing"]["calibrated_probability_at_threshold"] = float(1 / (1 + math.exp(-z)))
        if calibrator is None:
            row["bayes"] = {"status": "not available (no valid calibrator)"}
        else:
            mask = bayes_alert_mask(scores, calibrator["A"], calibrator["B"], r, formulation)
            point = operating_point(positive, mask, [r], duration_hours)
            fn = point["fn"]
            reviewed = point["alerts"] if formulation == PRIMARY else point["fp"]
            cost = reviewed + r * fn
            row["bayes"] = {"probability_threshold": 1.0 / r if formulation == PRIMARY else 1.0 / (1.0 + r),
                            "calibrated_logit_threshold": bayes_logit_threshold(r, formulation),
                            **{k: v for k, v in point.items() if k != "by_R"},
                            "cost_in_review_units": cost, "cost_per_hour_in_review_units": cost / duration_hours}
            if formulation == PRIMARY:
                row["bayes"]["oracle_cost_per_hour_same_alerts"] = point["by_R"][0]["oracle_cost_per_hour_same_alerts"]
            e = row["empirical_cost_minimizing"]
            d_alerts, d_tp = e["alerts"] - point["alerts"], e["tp"] - point["tp"]
            row["empirical_minus_bayes"] = {
                "delta_alerts": d_alerts, "delta_tp": d_tp,
                "delta_cost_per_hour": e["cost_per_hour_in_review_units"] - row["bayes"]["cost_per_hour_in_review_units"],
                "pairwise_break_even_R": _ratio(d_alerts, d_tp) if d_tp != 0 else None,
                "note": "the gap between the Bayes and the empirical threshold is a calibration diagnostic "
                        "(Section 6.6); the empirical threshold is fitted to these rows (optimistic in-sample)"}
        n_positive = int(np.asarray(positive, dtype=bool).sum())
        row["no_review_cost_per_hour"] = r * n_positive / duration_hours  # identical in both formulations
        rows.append(row)
    return rows
