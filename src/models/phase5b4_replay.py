"""W1 -> W2 decision replay (protocol step 8, Section 10), Phase 5B-4 part B.

A **temporal-transfer diagnostic** that never affects the champion. It checks
the *W1-trained decision procedure*, not the full-validation champion (whose
selection used all validation rows).

Nothing is refitted: the 28 cached validation score vectors and the 28 ``T_cal``
calibrators are reused. Every decision is made on W1 only (:func:`w1_decisions`
receives W1 arrays and nothing else), frozen, and measured on W2:

* hyperparameters per family: max W1 AP, Section 5.4 tie-break;
* empirical cost-minimizing threshold per R [H] (owner decision D3);
* K-equivalent thresholds for the scaled K grid: the score of the K-th ranked W1
  row under the Section 9.2 key; on W2 the policy is ``score >= t``;
* Bayes thresholds ``p* = 1/R`` (derived, no labels) with the selected
  configuration's own calibrator;
* replay champion (descriptive): LR unless the 95% paired stratified i.i.d.
  bootstrap interval of W1 ``AP(HGB) - AP(LR)`` has lower bound > 0 (B = 2,000).

Quantities (Section 10.3): Q1 = W1-selected decision measured on W2 (headline);
Q2 = W2 retrospective oracle (not deployable); Q3 = selection-aware procedure
bootstrap; regret = Q2 - Q1, material only outside the 95% band of the
per-replicate regrets.

**Owner decision D2 (2026-12-01), a documented interpretation of Section 10.3:**
Q3 is run separately per family, with B = 2,000 stratified i.i.d. resamples of
W1 and W2 drawn independently and a fresh ``default_rng(0)`` per analysis; in
each replicate the family's hyperparameters and thresholds are re-selected on
the W1 resample and measured on the W2 resample. The replay champion is
computed once, outside Q3 (no nested bootstrap). Q3 covers AP, cost per hour
per R and threshold precision / recall / alert counts. Queue metrics on W2 get
point estimates with leave-one-15-min-block-out and leave-one-burst-out ranges
only (burst = consecutive frauds with gaps <= 300 s). A 10-min block version
(16 units per window) is a sensitivity for AP and cost only.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.validation_blocks import assign_blocks, block_edges
from src.evaluation import block_bootstrap as bb
from src.evaluation import calibration as cal
from src.evaluation import cost_thresholds as ct
from src.evaluation import queue as qu
from src.evaluation.capacity import fixed_k_metrics
from src.models import phase5_grid as grid
from src.models.ranking_score import calibrated_logits

BURST_GAP_SECONDS = 300
LEAVE_OUT_BLOCK_SECONDS = 15 * 60
SENSITIVITY_BLOCK_SECONDS = 10 * 60
REPLAY_SLA_HOURS_MAX = 2  # Section 10.4: 4 h is never binding in a 2.5-hour window
LEVEL = 0.95


@dataclasses.dataclass
class Window:
    """One window's arrays (aligned) and its period."""
    name: str
    positive: np.ndarray
    times: np.ndarray
    positions: np.ndarray
    amounts: np.ndarray
    scores: dict  # config_id -> float64 scores
    start: int
    end: int

    @property
    def hours(self) -> float:
        return (self.end - self.start + 1) / 3600.0

    def ranked(self) -> dict:
        if not hasattr(self, "_ranked"):
            self._ranked = {cid: Ranked(s, self.positive, self.times, self.positions)
                            for cid, s in self.scores.items()}
        return self._ranked


class Ranked:
    """Scores in the Section 9.2 review order with their unique-score groups (fast weighted statistics)."""

    def __init__(self, scores, positive, times, positions):
        self.core = bb.RankedScores(scores, positive, times, positions, True)
        self.ordered = np.asarray(scores, dtype=np.float64)[self.core.order]
        self.group_scores = self.ordered[self.core.group_end]
        self.neg_ordered = -self.ordered
        self.n = len(self.ordered)

    def cumulative(self, w=None):
        ws = np.ones(self.n) if w is None else np.asarray(w, dtype=np.float64)[self.core.order]
        return np.cumsum(ws), np.cumsum(ws * self.core.positive_sorted)

    def curve(self, w=None):
        """(thresholds with None = review none, alerts, tp, n_positive) over unique-score groups, descending."""
        cw, ctp = self.cumulative(w)
        ends = self.core.group_end
        return [None] + self.group_scores.tolist(), np.r_[0.0, cw[ends]], np.r_[0.0, ctp[ends]], float(ctp[-1])

    def counts_at(self, threshold, cumulative) -> tuple[float, float]:
        """Weighted (alerts, TP) with ``score >= threshold``; ``None`` = review none."""
        if threshold is None:
            return 0.0, 0.0
        idx = int(np.searchsorted(self.neg_ordered, -threshold, side="right"))
        if idx == 0:
            return 0.0, 0.0
        cw, ctp = cumulative
        return float(cw[idx - 1]), float(ctp[idx - 1])

    def kth_threshold(self, k: int, w=None) -> float:
        """Score of the K-th reviewed row under the Section 9.2 key (weighted: K-th unit of weight)."""
        if w is None:
            return float(self.ordered[k - 1])
        cw = np.cumsum(np.asarray(w, dtype=np.float64)[self.core.order])
        return float(self.ordered[int(np.searchsorted(cw, k, side="left"))])


def select_thresholds(curve, r_grid, formulation=ct.PRIMARY) -> list:
    """D3 rule for every R at once: minimum cost, ties to the higher threshold (earlier candidate)."""
    thresholds, alerts, tp, n_positive = curve
    reviewed = alerts if formulation == ct.PRIMARY else alerts - tp
    out = []
    for r in r_grid:
        costs = reviewed + r * (n_positive - tp)
        out.append(thresholds[int(np.argmin(costs))])
    return out


def _family_configs(configurations, family):
    return [c for c in configurations if c["family"] == family]


def _ap_rows(configs, aps):
    return [{"config_id": c["config_id"], "family": c["family"], "params": c["params"],
             "average_precision": float(aps[c["config_id"]])} for c in configs]


# ---------------------------------------------------------------------------
# Decisions on W1 only
# ---------------------------------------------------------------------------

def w1_decisions(w1: Window, configurations: list[dict], calibrators: dict, r_grid, ks) -> dict:
    """Every replay decision, from W1 arrays only. W2 is not an argument, so its labels cannot enter."""
    out = {}
    for family in grid.FAMILIES:
        configs = _family_configs(configurations, family)
        aps = {c["config_id"]: average_precision_score(w1.positive, w1.scores[c["config_id"]]) for c in configs}
        selection = grid.select_within_family(_ap_rows(configs, aps), family)
        cid = selection["selected_config_id"]
        s = w1.scores[cid]
        ranked = w1.ranked()[cid]
        curve = ranked.curve()
        empirical = select_thresholds(curve, r_grid)
        k_rows = []
        for k in ks:
            fk = fixed_k_metrics(w1.positive, s, w1.times, w1.positions, k)
            t = ranked.kth_threshold(k)
            k_rows.append({"k": int(k), "threshold_decision_function": t,
                           "w1_alerts_at_threshold": int((s >= t).sum()),
                           "w1_ties_at_threshold": fk["ties"]})
        calibrator = calibrators[cid]
        out[family] = {
            "selected_config_id": cid,
            "selection": {k: selection[k] for k in ("selected_average_precision", "max_average_precision",
                                                    "median_average_precision", "spread_max_minus_median",
                                                    "tie_group")},
            "w1_average_precision_by_config": {c: float(v) for c, v in aps.items()},
            "empirical_cost_thresholds": [{"R": float(r), "threshold_decision_function": t,
                                           "review_none": t is None} for r, t in zip(r_grid, empirical)],
            "k_equivalent_thresholds": k_rows,
            "calibrator": ({"A": calibrator["A"], "B": calibrator["B"], "calibrated": True}
                           if calibrator["calibrated"] else {"calibrated": False}),
            "bayes_thresholds": ([{"R": float(r), "probability_threshold": 1.0 / r,
                                   "calibrated_logit_threshold": ct.bayes_logit_threshold(r)} for r in r_grid]
                                 if calibrator["calibrated"] else "not available (no valid calibrator)"),
        }
    return out


def replay_champion(w1: Window, decisions: dict, n_replicates: int, seed: int) -> dict:
    """Reduced Section 4.3 rule on W1 (descriptive): LR unless the W1 delta-AP interval is above 0."""
    lr, hgb = decisions[grid.LR]["selected_config_id"], decisions[grid.HGB]["selected_config_id"]
    ranked = {cid: w1.ranked()[cid].core for cid in (lr, hgb)}
    rep = bb.stratified_iid_bootstrap(ranked, w1.positive, n_replicates, seed, True)
    observed = ranked[hgb].average_precision() - ranked[lr].average_precision()
    summary = bb.interval_summary(rep["ap"][hgb] - rep["ap"][lr], observed, LEVEL)
    promoted = summary.get("lower") is not None and summary["lower"] > 0
    return {"pair": {"LR": lr, "HGB": hgb}, "delta_ap_hgb_minus_lr_w1": summary,
            "n_replicates": n_replicates, "seed": seed, "scheme": "paired class-stratified i.i.d. bootstrap of W1",
            "replay_champion_family": grid.HGB if promoted else grid.LR,
            "replay_champion_config_id": hgb if promoted else lr,
            "rule": "LR kept unless the 95% percentile lower bound of W1 delta AP > 0 (descriptive only)"}


# ---------------------------------------------------------------------------
# Measurement on W2 (Q1) and the W2 retrospective oracle (Q2)
# ---------------------------------------------------------------------------

def _rates(alerts, tp, n_positive, hours):
    return {"alerts": int(alerts), "tp": int(tp), "fp": int(alerts - tp), "fn": int(n_positive - tp),
            "precision": tp / alerts if alerts else None, "recall": tp / n_positive if n_positive else None,
            "alerts_per_hour": alerts / hours}


def _calibration_summary(positive, scores, calibrator) -> dict:
    z = calibrated_logits(scores, calibrator["A"], calibrator["B"])
    m = cal.calibration_metrics(positive, expit(z), z, with_intervals=False)
    return {"n_rows": m["n_rows"], "n_positive": m["n_positive"], "prevalence": m["prevalence"],
            "mean_predicted_probability": m["mean_predicted_probability"],
            "observed_expected": m["observed_expected"], "brier_score": m["brier_score"],
            "brier_skill": m["brier_skill"]}


def measure(decisions: dict, w1: Window, w2: Window, configurations, r_grid) -> dict:
    """Q1 (frozen W1 decisions on W2), the W1 in-sample values beside them, and Q2 with the regrets."""
    out = {}
    for family in grid.FAMILIES:
        d = decisions[family]
        cid = d["selected_config_id"]
        s1, s2 = w1.scores[cid], w2.scores[cid]
        configs = _family_configs(configurations, family)
        ap_w2 = {c["config_id"]: average_precision_score(w2.positive, w2.scores[c["config_id"]]) for c in configs}
        oracle_cid = grid.select_within_family(_ap_rows(configs, ap_w2), family)["selected_config_id"]
        q1_ap = ap_w2[cid]
        q2_ap = ap_w2[oracle_cid]
        ranking = {"w1": {"average_precision_in_sample_optimistic": float(average_precision_score(w1.positive, s1)),
                          "roc_auc": float(roc_auc_score(w1.positive, s1)),
                          "prevalence": float(w1.positive.mean()), "n_positive": int(w1.positive.sum()),
                          "n_rows": int(len(s1))},
                   "w2": {"average_precision_q1": float(q1_ap), "roc_auc": float(roc_auc_score(w2.positive, s2)),
                          "prevalence": float(w2.positive.mean()), "n_positive": int(w2.positive.sum()),
                          "n_rows": int(len(s2))}}
        hyper = {"q1_average_precision_w2": float(q1_ap),
                 "q2_retrospective_oracle_not_deployable": {"config_id": oracle_cid, "average_precision_w2": float(q2_ap)},
                 "regret_q2_minus_q1": float(q2_ap - q1_ap),
                 "w2_ap_grid_spread": {"max": float(max(ap_w2.values())), "median": float(np.median(list(ap_w2.values()))),
                                       "min": float(min(ap_w2.values()))},
                 "w2_average_precision_by_config": {c: float(v) for c, v in ap_w2.items()}}

        r2 = w2.ranked()[cid]
        cum2 = r2.cumulative()
        r1, cum1 = w1.ranked()[cid], w1.ranked()[cid].cumulative()
        oracle_thresholds = select_thresholds(r2.curve(), r_grid)
        cost_rows = []
        for row, r, t_oracle in zip(d["empirical_cost_thresholds"], r_grid, oracle_thresholds):
            t = row["threshold_decision_function"]
            a2, tp2 = r2.counts_at(t, cum2)
            a1, tp1 = r1.counts_at(t, cum1)
            ao, tpo = r2.counts_at(t_oracle, cum2)
            p2 = float(w2.positive.sum())
            q1_cost = (a2 + r * (p2 - tp2)) / w2.hours
            oracle_cost = (ao + r * (p2 - tpo)) / w2.hours
            cost_rows.append({
                "R": float(r), "threshold_decision_function": t,
                "q1_w2": {**_rates(a2, tp2, p2, w2.hours), "cost_per_hour_in_review_units": q1_cost},
                "w1_in_sample": {**_rates(a1, tp1, float(w1.positive.sum()), w1.hours),
                                 "cost_per_hour_in_review_units":
                                     (a1 + r * (float(w1.positive.sum()) - tp1)) / w1.hours},
                "q2_retrospective_oracle_not_deployable": {"threshold_decision_function": t_oracle,
                                                           "cost_per_hour_in_review_units": oracle_cost,
                                                           "alerts": int(ao), "tp": int(tpo)},
                "cost_regret_per_hour": q1_cost - oracle_cost,
                "no_review_cost_per_hour_w2": r * p2 / w2.hours})

        k_rows = []
        for row in d["k_equivalent_thresholds"]:
            t = row["threshold_decision_function"]
            a2, tp2 = r2.counts_at(t, cum2)
            a1, tp1 = r1.counts_at(t, cum1)
            k_rows.append({"k": row["k"], "threshold_decision_function": t,
                           "w1": _rates(a1, tp1, float(w1.positive.sum()), w1.hours),
                           "q1_w2": _rates(a2, tp2, float(w2.positive.sum()), w2.hours),
                           "alerts_per_hour_ratio_w2_over_w1": (a2 / w2.hours) / (a1 / w1.hours) if a1 else None})

        bayes, calibration = "not available (no valid calibrator)", "not available (no valid calibrator)"
        if d["calibrator"]["calibrated"]:
            A, B = d["calibrator"]["A"], d["calibrator"]["B"]
            bayes = []
            for r in r_grid:
                m1, m2 = ct.bayes_alert_mask(s1, A, B, r), ct.bayes_alert_mask(s2, A, B, r)
                a1, tp1 = float(m1.sum()), float((m1 & w1.positive).sum())
                a2, tp2 = float(m2.sum()), float((m2 & w2.positive).sum())
                p2 = float(w2.positive.sum())
                bayes.append({"R": float(r), "probability_threshold": 1.0 / r,
                              "w1": _rates(a1, tp1, float(w1.positive.sum()), w1.hours),
                              "q1_w2": {**_rates(a2, tp2, p2, w2.hours),
                                        "cost_per_hour_in_review_units": (a2 + r * (p2 - tp2)) / w2.hours}})
            calibration = {"w1": _calibration_summary(w1.positive, s1, d["calibrator"]),
                           "w2": _calibration_summary(w2.positive, s2, d["calibrator"]),
                           "note": "O/E is expected to move with prevalence (W1 to W2); descriptive only"}
        out[family] = {"config_id": cid, "ranking_w1_vs_w2": ranking, "hyperparameters": hyper,
                       "empirical_cost_thresholds": cost_rows, "k_equivalent_thresholds": k_rows,
                       "bayes_thresholds": bayes, "calibration_transfer": calibration}
    return out


# ---------------------------------------------------------------------------
# Q3: selection-aware procedure bootstrap, per family (D2)
# ---------------------------------------------------------------------------

def stratified_weights(rng, positive) -> np.ndarray:
    """Integer weights of one class-stratified i.i.d. resample: frauds first, then legitimate rows."""
    y = np.asarray(positive, dtype=bool)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    w = np.zeros(len(y))
    w[pos] = np.bincount(rng.integers(0, pos.size, pos.size), minlength=pos.size)
    w[neg] = np.bincount(rng.integers(0, neg.size, neg.size), minlength=neg.size)
    return w


def block_weights(rng, blocks: np.ndarray, n_blocks: int) -> np.ndarray:
    """Integer weights of one i.i.d. resample of whole time blocks (n_blocks drawn with replacement)."""
    counts = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)
    return counts[blocks].astype(np.float64)


def procedure_replicate(family_configs, w1: Window, w2: Window, w1_weights, w2_weights, calibrators, r_grid, ks,
                        with_thresholds: bool = True) -> dict | None:
    """Re-make the family's W1 decisions on the W1 resample and measure them on the W2 resample."""
    if w1_weights @ w1.positive == 0 or w2_weights @ w2.positive == 0:
        return None
    r1, r2 = w1.ranked(), w2.ranked()
    rows1 = [{"config_id": c["config_id"], "family": c["family"], "params": c["params"],
              "average_precision": r1[c["config_id"]].core.average_precision(w1_weights)} for c in family_configs]
    cid = grid.select_within_family(rows1, family_configs[0]["family"])["selected_config_id"]
    ap2 = {c["config_id"]: r2[c["config_id"]].core.average_precision(w2_weights) for c in family_configs}
    oracle_ap = max(ap2.values())
    out = {"config_id": cid, "ap": ap2[cid], "ap_regret": oracle_ap - ap2[cid]}
    p2 = float(w2_weights @ w2.positive)
    cum2 = r2[cid].cumulative(w2_weights)
    chosen = select_thresholds(r1[cid].curve(w1_weights), r_grid)
    oracle = select_thresholds(r2[cid].curve(w2_weights), r_grid)
    cost, regret, alerts, precision, recall = [], [], [], [], []
    for r, t, t_o in zip(r_grid, chosen, oracle):
        a, tp = r2[cid].counts_at(t, cum2)
        ao, tpo = r2[cid].counts_at(t_o, cum2)
        c, co = (a + r * (p2 - tp)) / w2.hours, (ao + r * (p2 - tpo)) / w2.hours
        cost.append(c)
        regret.append(c - co)
        alerts.append(a)
        precision.append(tp / a if a else math.nan)
        recall.append(tp / p2)
    out.update(cost_per_hour=cost, cost_regret_per_hour=regret, cost_threshold_alerts=alerts,
               cost_threshold_precision=precision, cost_threshold_recall=recall)
    if not with_thresholds:
        return out
    k_alerts, k_precision, k_recall = [], [], []
    for k in ks:
        a, tp = r2[cid].counts_at(r1[cid].kth_threshold(k, w1_weights), cum2)
        k_alerts.append(a)
        k_precision.append(tp / a if a else math.nan)
        k_recall.append(tp / p2)
    out.update(k_alerts=k_alerts, k_precision=k_precision, k_recall=k_recall)
    calibrator = calibrators[cid]
    if calibrator["calibrated"]:
        s2 = w2.scores[cid]
        b_cost, b_alerts, b_precision, b_recall = [], [], [], []
        for r in r_grid:
            m = ct.bayes_alert_mask(s2, calibrator["A"], calibrator["B"], r)
            a, tp = float(w2_weights[m].sum()), float(w2_weights[m & w2.positive].sum())
            b_cost.append((a + r * (p2 - tp)) / w2.hours)
            b_alerts.append(a)
            b_precision.append(tp / a if a else math.nan)
            b_recall.append(tp / p2)
        out.update(bayes_cost_per_hour=b_cost, bayes_alerts=b_alerts, bayes_precision=b_precision,
                   bayes_recall=b_recall)
    return out


def _band(values, observed=None) -> dict:
    v = np.asarray(values, dtype=np.float64)
    finite = v[np.isfinite(v)]
    out = {"n_valid": int(finite.size), "n_undefined": int(v.size - finite.size)}
    if finite.size < 2:
        return {**out, "status": "not estimable"}
    lower, upper = np.percentile(finite, [2.5, 97.5])
    out.update({"lower_2_5": float(lower), "upper_97_5": float(upper), "median": float(np.median(finite))})
    if observed is not None:
        out["observed"] = float(observed)
    return out


def procedure_bootstrap(family: str, configurations, w1: Window, w2: Window, calibrators, r_grid, ks,
                        n_replicates: int, seed: int, scheme: str = "stratified_iid") -> dict:
    """Q3 for one family: fresh ``default_rng(seed)``; per replicate W1 then W2 weights are drawn."""
    configs = _family_configs(configurations, family)
    rng = np.random.default_rng(seed)
    if scheme == "stratified_iid":
        draw = {"w1": lambda: stratified_weights(rng, w1.positive), "w2": lambda: stratified_weights(rng, w2.positive)}
        units = None
    elif scheme == "block_10min":
        units = {}
        for name, w in (("w1", w1), ("w2", w2)):
            edges = block_edges(w.start, w.end, SENSITIVITY_BLOCK_SECONDS)
            units[name] = (assign_blocks(w.times, edges), len(edges) - 1)
        draw = {name: (lambda name=name: block_weights(rng, *units[name])) for name in ("w1", "w2")}
    else:
        raise ValueError(f"Unknown scheme {scheme!r}.")
    reps, dropped = [], 0
    for _ in range(n_replicates):
        a, b = draw["w1"](), draw["w2"]()
        rep = procedure_replicate(configs, w1, w2, a, b, calibrators, r_grid, ks,
                                  with_thresholds=scheme == "stratified_iid")
        if rep is None:
            dropped += 1
            continue
        reps.append(rep)
    ids, counts = np.unique([r["config_id"] for r in reps], return_counts=True)
    out = {"scheme": scheme, "n_replicates": n_replicates, "seed": seed, "generator": "fresh numpy default_rng",
           "n_dropped_zero_fraud": dropped,
           "units_per_window": {k: int(v[1]) for k, v in units.items()} if units else None,
           "selection_frequency": {str(i): int(c) for i, c in zip(ids, counts)},
           "ap": _band([r["ap"] for r in reps]), "ap_regret": _band([r["ap_regret"] for r in reps]),
           "by_R": []}
    for j, r in enumerate(r_grid):
        row = {"R": float(r)}
        for key in ("cost_per_hour", "cost_regret_per_hour", "cost_threshold_alerts", "cost_threshold_precision",
                    "cost_threshold_recall", "bayes_cost_per_hour", "bayes_alerts", "bayes_precision",
                    "bayes_recall"):
            values = [rep[key][j] for rep in reps if key in rep]
            if values:
                row[key] = _band(values)
        out["by_R"].append(row)
    if scheme == "stratified_iid":
        out["by_k"] = [{"k": int(k), **{key: _band([rep[key][j] for rep in reps])
                                        for key in ("k_alerts", "k_precision", "k_recall")}}
                       for j, k in enumerate(ks)]
    return out


def materiality(observed: float, band: dict) -> dict:
    """Section 10.5: material only if the observed regret lies outside the 95% band of replicate regrets."""
    if "lower_2_5" not in band:
        return {"observed_regret": observed, "status": "not estimable"}
    outside = observed < band["lower_2_5"] or observed > band["upper_97_5"]
    return {"observed_regret": observed, "replicate_band_95": [band["lower_2_5"], band["upper_97_5"]],
            "material": bool(outside),
            "reading": ("material: outside the 95% band of per-replicate regrets" if outside else
                        "not distinguishable from selection optimism and sampling noise")}


# ---------------------------------------------------------------------------
# Queue on W2 with leave-one-out ranges
# ---------------------------------------------------------------------------

def fraud_bursts(times, positive, gap_seconds: int = BURST_GAP_SECONDS) -> list[np.ndarray]:
    """Row indices of each burst: consecutive frauds (in time) with gaps <= ``gap_seconds``."""
    frauds = np.flatnonzero(np.asarray(positive, dtype=bool))
    if frauds.size == 0:
        return []
    frauds = frauds[np.argsort(np.asarray(times)[frauds], kind="stable")]
    t = np.asarray(times, dtype=np.float64)[frauds]
    breaks = np.flatnonzero(np.diff(t) > gap_seconds) + 1
    return np.split(frauds, breaks)


_QUEUE_KEYS = ("tp", "n_positive", "recall_within_sla", "precision_of_reviewed")


def queue_with_ranges(w2: Window, scores, capacity: int, sla_hours: float) -> dict:
    """Point estimate on W2 plus leave-one-15-min-block-out and leave-one-burst-out ranges (period fixed)."""
    def run(keep):
        m = qu.run_queue(scores[keep], w2.times[keep], w2.positions[keep], w2.positive[keep], capacity, sla_hours,
                         w2.start, w2.end, w2.amounts[keep])
        return m

    full = np.ones(len(scores), dtype=bool)
    point = run(full)
    edges = block_edges(w2.start, w2.end, LEAVE_OUT_BLOCK_SECONDS)
    blocks = assign_blocks(w2.times, edges)
    by_block = [run(blocks != j) for j in range(len(edges) - 1)]
    bursts = fraud_bursts(w2.times, w2.positive)
    by_burst = []
    for rows in bursts:
        keep = full.copy()
        keep[rows] = False
        by_burst.append(run(keep))

    def rng_of(results):
        out = {}
        for k in _QUEUE_KEYS:
            defined = [r[k] for r in results if r[k] is not None and not _nan(r[k])]
            out[k] = [min(defined), max(defined)] if defined else None
        return out

    return {"queue_capacity_per_hour": capacity, "sla_hours": sla_hours, "point": point,
            "leave_one_15min_block_out": {"n_blocks": len(by_block), "range": rng_of(by_block)},
            "leave_one_burst_out": {"n_bursts": len(bursts), "burst_sizes": [int(len(b)) for b in bursts],
                                    "range": rng_of(by_burst)}}


def _nan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)
