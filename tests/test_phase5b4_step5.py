"""Tests for Phase 5B-4 part A: the time-based queue, bucketed top-k and per-R thresholds.

The queue cases Q1-Q5 are the hand-computed boundary cases pre-registered in
protocol Section 12.2 (t0 = 0, delta = 10 s, S = 20 s). Everything here uses
synthetic data only; nothing is fitted.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.evaluation import cost_thresholds as ct
from src.evaluation import queue as qu
from src.evaluation.threshold import threshold_curve

DELTA, S = 10, 20


def toy(rows, t1, drain=True):
    """rows = [(id, arrival, score)] in file order."""
    ids = [r[0] for r in rows]
    times = np.array([r[1] for r in rows], dtype=float)
    scores = np.array([r[2] for r in rows], dtype=float)
    sim = qu.simulate_queue(scores, times, np.arange(len(rows)), DELTA, S, 0, t1, drain=drain)
    reviewed_at = {ids[i]: sim["review_time"][i] for i in range(len(rows)) if sim["status"][i] == qu.REVIEWED}
    status = {ids[i]: int(sim["status"][i]) for i in range(len(rows))}
    return sim, reviewed_at, status, ids


class TestPreRegisteredQueueCases(unittest.TestCase):
    def test_q1_first_slot_and_arrival_at_a_slot_time(self):
        sim, reviewed, status, _ = toy([("x1", 0, 0.2), ("x2", 10, 0.9)], t1=20)
        self.assertEqual(sim["slots"].tolist(), [10, 20])  # no slot at t0 = 0
        self.assertEqual(reviewed, {"x2": 10, "x1": 20})  # x1 at age 20 = S is still eligible
        self.assertEqual(int(sim["idle"].sum()), 0)
        self.assertNotIn(qu.EXPIRED, status.values())

    def test_q2_expiry_before_selection_and_an_idle_slot(self):
        sim, reviewed, status, _ = toy([("x1", 0, 0.2), ("x2", 5, 0.9), ("x3", 6, 0.8)], t1=30)
        self.assertEqual(reviewed, {"x2": 10, "x3": 20})
        self.assertEqual(status["x1"], qu.EXPIRED)
        self.assertEqual(sim["idle"].tolist(), [False, False, True])

    def test_q3_idle_capacity_is_lost_not_deferred(self):
        sim, reviewed, _, _ = toy([("x1", 0, 0.5), ("x2", 21, 0.9), ("x3", 22, 0.8)], t1=40)
        self.assertEqual(reviewed, {"x1": 10, "x2": 30, "x3": 40})
        self.assertNotEqual(reviewed["x3"], 30)  # never two reviews in one slot
        self.assertEqual(sim["idle"].tolist(), [False, True, False, False])

    def test_q4_tie_break_inside_the_queue(self):
        sim, reviewed, status, _ = toy([("x2", 1, 0.7), ("x3", 1, 0.7), ("x1", 3, 0.7)], t1=30)
        self.assertEqual(reviewed, {"x2": 10, "x3": 20})
        self.assertEqual(status["x1"], qu.EXPIRED)
        self.assertEqual(int(sim["idle"].sum()), 1)

    def test_q5_expired_versus_censored_and_drain(self):
        rows = [("x1", 0, 0.9), ("x2", 0, 0.8), ("x3", 0, 0.1), ("x4", 15, 0.05)]
        sim, reviewed, status, ids = toy(rows, t1=25)
        self.assertEqual(reviewed, {"x1": 10, "x2": 20})
        self.assertEqual((sim["tau_last"], sim["next_slot_after_period"]), (20, 30))
        self.assertEqual(status["x3"], qu.EXPIRED)
        self.assertEqual(status["x4"], qu.CENSORED)
        self.assertEqual(sim["drain_review_time"][ids.index("x4")], 30)
        self.assertEqual(sim["n_drain_slots"], 1)
        m = qu.queue_metrics(sim, np.array([0, 0, 0, 1], bool), np.array([0, 0, 0, 15.0]))
        self.assertEqual((m["expired"]["rows"], m["censored"]["rows"], m["censored"]["frauds"]), (1, 1, 1))
        self.assertEqual(m["recall_within_sla"], 0.0)  # censored counts as not caught
        self.assertEqual(m["drain_sensitivity"]["recall"], 1.0)


class TestQueueProperties(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.n = 3_000
        self.times = np.sort(rng.integers(0, 20_000, self.n)).astype(float)
        self.scores = np.round(rng.normal(size=self.n), 2)  # many ties
        self.y = rng.random(self.n) < 0.01
        self.pos = np.arange(self.n) * 3 + 7

    def test_permuting_labels_leaves_the_reviewed_set_unchanged(self):
        a = qu.simulate_queue(self.scores, self.times, self.pos, 360, 3600, 0, 20_000)
        b = qu.simulate_queue(self.scores, self.times, self.pos, 360, 3600, 0, 20_000)
        np.testing.assert_array_equal(a["review_time"], b["review_time"])
        m1 = qu.queue_metrics(a, self.y, self.times)
        m2 = qu.queue_metrics(a, np.random.default_rng(9).permutation(self.y), self.times)
        self.assertEqual(m1["n_reviewed"], m2["n_reviewed"])

    def test_every_row_has_exactly_one_status_and_one_review_per_busy_slot(self):
        sim = qu.simulate_queue(self.scores, self.times, self.pos, 72, 3600, 0, 20_000)
        self.assertTrue(np.isin(sim["status"], [qu.REVIEWED, qu.EXPIRED, qu.CENSORED]).all())
        reviewed_times = sim["review_time"][sim["status"] == qu.REVIEWED]
        self.assertEqual(len(np.unique(reviewed_times)), len(reviewed_times))
        self.assertEqual(len(reviewed_times) + int(sim["idle"].sum()), len(sim["slots"]))
        delays = reviewed_times - self.times[sim["status"] == qu.REVIEWED]
        self.assertTrue(((delays >= 0) & (delays <= 3600)).all())

    def test_eligible_backlog_matches_a_brute_force_count(self):
        sim = qu.simulate_queue(self.scores, self.times, self.pos, 360, 1800, 0, 20_000, drain=False)
        for j, tau in enumerate(sim["slots"][:20]):
            eligible = (self.times <= tau) & (tau - self.times <= 1800)
            not_yet = np.isnan(sim["review_time"]) | (sim["review_time"] >= tau)
            self.assertEqual(sim["eligible_unreviewed"][j], int((eligible & not_yet).sum()))

    def test_oracle_reaches_at_least_the_model_recall(self):
        model = qu.run_queue(self.scores, self.times, self.pos, self.y, 10, 1, 0, 20_000)
        oracle = qu.run_queue(qu.oracle_scores(self.y), self.times, self.pos, self.y, 10, 1, 0, 20_000)
        self.assertGreaterEqual(oracle["tp"], model["tp"])

    def test_slot_seconds_of_the_frozen_capacities(self):
        self.assertEqual([qu.slot_seconds(c) for c in (5, 10, 20, 50)], [720, 360, 180, 72])
        with self.assertRaises(ValueError):
            qu.slot_seconds(7)


class TestBucketedTopK(unittest.TestCase):
    def test_bucket_edges_with_offset_and_proration(self):
        edges = qu.bucket_edges(0, 9_999, 3_600, 900)
        self.assertEqual(edges.tolist(), [0, 900, 4_500, 8_100, 10_000])
        times = np.array([0, 100, 1_000, 1_001, 9_000], dtype=float)
        scores = np.array([0.1, 0.9, 0.5, 0.6, 0.7])
        result = qu.bucketed_top_k(scores, times, np.arange(5), 10, 3_600, 0, 9_999, 900)
        self.assertEqual(result["capacities"], [2, 10, 10, 5])  # floor(10 * 900/3600), ..., floor(10 * 1900/3600)
        self.assertTrue(result["reviewed"].all())

    def test_capacity_is_binding_within_a_bucket(self):
        times = np.zeros(5)
        scores = np.array([0.1, 0.9, 0.5, 0.9, 0.7])
        result = qu.bucketed_top_k(scores, times, np.arange(5), 1, 7_200, 0, 7_199, 0)
        self.assertEqual(result["capacities"], [2])
        self.assertEqual(np.flatnonzero(result["reviewed"]).tolist(), [1, 3])


class TestCostThresholds(unittest.TestCase):
    def test_review_none_wins_ties_and_inclusive_rule(self):
        y = np.array([1, 0], bool)
        s = np.array([0.5, 0.5])
        # R = 2: review both -> cost 2; review none -> cost 2. Tie -> the higher threshold (review none).
        chosen = ct.select_cost_threshold(y, s, 2.0)
        self.assertTrue(chosen["review_none"])
        self.assertIsNone(chosen["threshold"])
        chosen = ct.select_cost_threshold(y, s, 3.0)
        self.assertEqual(chosen["threshold"], 0.5)
        self.assertEqual(ct.alerted(s, chosen["threshold"]).sum(), 2)  # score >= t

    def test_cost_tie_goes_to_the_higher_score_threshold(self):
        y = np.array([1, 0, 1, 0, 0], bool)
        s = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        # R = 2: t=5 -> 1 + 2*1 = 3; t=3 -> 3 + 0 = 3; review none -> 4. Tie between 5 and 3 -> 5.
        chosen = ct.select_cost_threshold(y, s, 2.0)
        self.assertEqual((chosen["threshold"], chosen["n_tied_minimum_cost_candidates"]), (5.0, 2))

    def test_classical_formulation_ignores_the_cost_of_reviewing_a_fraud(self):
        y = np.array([1, 0], bool)
        s = np.array([2.0, 1.0])
        self.assertEqual(ct.select_cost_threshold(y, s, 0.5, ct.CLASSICAL)["threshold"], 2.0)
        self.assertTrue(ct.select_cost_threshold(y, s, 0.5, ct.PRIMARY)["review_none"])

    def test_operating_curve_matches_the_phase4c_threshold_curve(self):
        rng = np.random.default_rng(5)
        p = np.round(rng.random(500), 3)
        y = rng.random(500) < 0.1
        curve = ct.operating_curve(y, p)
        reference = threshold_curve(y.astype(int), p)
        self.assertEqual(curve["threshold_values"][::-1].tolist(), reference["threshold"])
        self.assertEqual(curve["tp"][1:][::-1].astype(int).tolist(), reference["tp"])
        self.assertEqual((curve["alerts"][1:] - curve["tp"][1:])[::-1].astype(int).tolist(), reference["fp"])

    def test_integer_weights_equal_the_expanded_sample(self):
        rng = np.random.default_rng(6)
        s = np.round(rng.normal(size=300), 1)
        y = rng.random(300) < 0.05
        w = rng.integers(0, 3, 300)
        weighted = ct.select_cost_threshold(y, s, 20.0, weights=w)
        expanded = ct.select_cost_threshold(np.repeat(y, w), np.repeat(s, w), 20.0)
        self.assertEqual((weighted["threshold"], weighted["cost"]), (expanded["threshold"], expanded["cost"]))

    def test_bayes_threshold_and_break_even_identities(self):
        self.assertAlmostEqual(1 / (1 + math.exp(-ct.bayes_logit_threshold(20.0))), 1 / 20)
        self.assertAlmostEqual(ct.bayes_logit_threshold(20.0, ct.CLASSICAL), -math.log(20.0))
        point = ct.operating_point(np.array([1, 0, 0, 1], bool), np.array([1, 1, 1, 0], bool), [10.0], 2.0)
        self.assertEqual((point["tp"], point["fp"], point["fn"]), (1, 2, 1))
        self.assertEqual(point["break_even_R"], 3.0)  # 1 / precision
        self.assertEqual(point["classical_break_even_R"], 2.0)  # FP / TP
        self.assertEqual(point["by_R"][0]["cost_in_review_units"], 3 + 10.0)
        self.assertEqual(point["by_R"][0]["oracle_cost_per_hour_same_alerts"], 3 / 2.0)  # 2 frauds caught by 3 alerts

    def test_per_r_rows_have_both_thresholds(self):
        rng = np.random.default_rng(7)
        s = rng.normal(size=2_000)
        y = rng.random(2_000) < 1 / (1 + np.exp(-(3 * s - 7)))
        rows = ct.per_r_thresholds(y, s, {"A": 3.0, "B": -7.0}, [5, 50], 1.0)
        for row in rows:
            self.assertIn("threshold_decision_function", row["empirical_cost_minimizing"])
            self.assertAlmostEqual(row["bayes"]["probability_threshold"], 1 / row["R"])
            e = row["empirical_cost_minimizing"]
            self.assertLessEqual(e["minimum_cost_in_review_units"], row["bayes"]["cost_in_review_units"])
        none = ct.per_r_thresholds(y, s, None, [5], 1.0)
        self.assertIn("not available", none[0]["bayes"]["status"])


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# Runner-level tests on synthetic data (synthetic fitting only; no real data)
# ---------------------------------------------------------------------------

import copy  # noqa: E402

from src.config import CREDITCARD  # noqa: E402
from src.data.temporal_windows import split_two_time_windows  # noqa: E402
from src.evaluation import evidence_labels as ev  # noqa: E402
from src.models import phase5b2_experiments as px  # noqa: E402
from src.models.phase4_continuity import score_diagnostics  # noqa: E402
from src.models.phase5_settings import pre_registered_configuration  # noqa: E402
from src.models.run_phase5b2_grid import compute_grid  # noqa: E402
from src.models import run_phase5b4 as r4  # noqa: E402
from src.reproducibility.manifest import dumps_strict  # noqa: E402
from tests.test_phase5b2_grid import synthetic_frame  # noqa: E402

_SYNTHETIC_CACHE: dict = {}


def synthetic_grid_run():
    """One synthetic 28-configuration grid run, shared by the 5B-4 test modules."""
    if "run" not in _SYNTHETIC_CACHE:
        _SYNTHETIC_CACHE["run"] = compute_grid(synthetic_frame(n=9_000, seed=1), CREDITCARD,
                                               check_hgb_determinism=False)
    return _SYNTHETIC_CACHE["run"]


def synthetic_records(run: dict) -> tuple[dict, dict]:
    """Recorded-grid and 5B-3 records that faithfully describe ``run`` (LR-10 champion, HGB-14 challenger)."""
    ops = pre_registered_configuration()["operations"]
    v = run["validation"]
    y, t, pos = v["Class"].to_numpy(), v["Time"].to_numpy(), v.index.to_numpy()
    labels = split_two_time_windows(v["Time"]).labels.astype(str).to_numpy()
    configurations = {}
    for cid, f in run["fitted"].items():
        track = px.evaluate_track(f["scores"]["validation"]["decision_function"], y, t, pos, labels,
                                  ops["fixed_k"], ops["fixed_k_windows"], 1)
        configurations[cid] = {"tracks": {"track_b_primary": r4._normalized(track)},
                               "t_cal_scores": {"decision_function": r4._normalized(
                                   score_diagnostics(f["scores"]["t_cal"]["decision_function"]))}}
    calibrators = r4.fit_calibrators(run, CREDITCARD, ["LR-10", "HGB-14"])
    phase5b3 = {"champion_decision": {"champion": "logistic_regression", "challenger": "hist_gradient_boosting",
                                      "champion_config_id": "LR-10", "challenger_config_id": "HGB-14",
                                      "e1_passed": False, "e2_passed": False, "rule": "frozen", "statement": "kept"},
                "calibration": {"calibrators": {
                    "LR": {"sigmoid_c_a": calibrators["LR-10"]}, "HGB": {"sigmoid_c_a": calibrators["HGB-14"]}}}}
    return {"configurations": configurations}, phase5b3


class TestPartARunnerSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid_run = synthetic_grid_run()
        cls.recorded, cls.phase5b3 = synthetic_records(cls.grid_run)
        cls.sections, cls.extra = r4.run_part_a(cls.grid_run, CREDITCARD, cls.recorded, cls.phase5b3)

    def test_sections_are_labelled_and_scenarios_disclosed(self):
        self.assertEqual(ev.missing_evidence_classes(self.sections, r4.EVIDENCE_SECTIONS), [])
        self.assertEqual(ev.scenario_violations(self.sections), [])
        for name in ("step5_time_based_queue", "step5_bucketed_top_k", "step5_recall_gap_vs_fixed_k",
                     "step5_per_r_thresholds"):
            self.assertEqual(self.sections[name][ev.EVIDENCE_KEY], ev.SIMULATED_OUTCOME)
        self.assertEqual(self.sections["step5_scenario_inputs"][ev.EVIDENCE_KEY], ev.ASSUMED_SCENARIO_INPUT)
        text = dumps_strict(self.sections)
        for symbol in ("$", "€", "£", "¥"):
            self.assertNotIn(symbol, text)

    def test_twelve_scenarios_with_oracle_and_matched_budget(self):
        queue = self.sections["step5_time_based_queue"]["scenarios"]
        self.assertEqual(len(queue), 12)
        for row in queue:
            self.assertEqual(set(row["by_model"]), {"LR-10", "HGB-14", r4.ORACLE})
        for gap in self.sections["step5_recall_gap_vs_fixed_k"]["scenarios"]:
            q = next(x for x in queue if (x["queue_capacity_per_hour"], x["sla_hours"]) ==
                     (gap["queue_capacity_per_hour"], gap["sla_hours"]))
            self.assertEqual(gap["matched_budget_k"], q["by_model"]["LR-10"]["n_slots"])

    def test_score_recompute_mismatch_is_a_hard_stop(self):
        tampered = copy.deepcopy(self.recorded)
        tampered["configurations"]["HGB-03"]["tracks"]["track_b_primary"]["validation"]["average_precision"] += 1e-15
        with self.assertRaises(r4.HardStop):
            r4.verify_score_cache(self.grid_run, CREDITCARD, tampered)

    def test_calibrator_mismatch_is_a_hard_stop(self):
        tampered = copy.deepcopy(self.phase5b3)
        tampered["calibration"]["calibrators"]["LR"]["sigmoid_c_a"]["A"] += 1e-12
        with self.assertRaises(r4.HardStop):
            r4.run_part_a(self.grid_run, CREDITCARD, self.recorded, tampered)

    def test_champion_is_quoted_not_recomputed(self):
        record = self.sections["champion_record"]
        self.assertEqual((record["champion_config_id"], record["challenger_config_id"]), ("LR-10", "HGB-14"))
        other = copy.deepcopy(self.phase5b3)
        other["champion_decision"]["champion_config_id"] = "HGB-14"
        with self.assertRaises(r4.HardStop):
            r4.champion_record(other)
