"""Tests for Phase 5B-4 part B: the W1 -> W2 decision replay (protocol Section 10).

Required safeguards: the W2 label-flip test (every frozen W1 decision
unchanged) and champion isolation (changing replay outputs leaves the recorded
champion unchanged). Synthetic data only, except the read-only checks on the
recorded result files (skipped when a file is absent).
"""

from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from src.config import CREDITCARD, PROJECT_ROOT
from src.data.validation_blocks import block_edges
from src.evaluation import cost_thresholds as ct
from src.evaluation import evidence_labels as ev
from src.evaluation.capacity import fixed_k_metrics
from src.models import phase5b4_replay as rp
from src.models import run_phase5b4 as r4
from src.reproducibility.manifest import dumps_strict
from tests.test_phase5b4_step5 import synthetic_grid_run, synthetic_records

RESULTS_4 = PROJECT_ROOT / "reports" / "phase5b4_results.json"
RESULTS_3 = PROJECT_ROOT / "reports" / "phase5b3_results.json"
B = 30


def flip_w2_labels(run: dict) -> dict:
    validation = run["validation"].copy()
    w1, _ = r4.build_windows(run, CREDITCARD, expected_w1_end=None)
    w2_rows = validation["Time"].to_numpy() > w1.end
    validation.loc[w2_rows, "Class"] = 1 - validation.loc[w2_rows, "Class"]
    return {**run, "validation": validation}


class TestReplaySynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid_run = synthetic_grid_run()
        cls.recorded, cls.phase5b3 = synthetic_records(cls.grid_run)
        cls.sections, extra = r4.run_part_a(cls.grid_run, CREDITCARD, cls.recorded, cls.phase5b3)
        cls.calibrators = extra["context"]["calibrators"]
        cls.replay, _ = r4.run_replay(cls.grid_run, CREDITCARD, cls.calibrators, cls.sections["champion_record"],
                                      n_replicates=B, expected_w1_end=None)

    def test_w2_label_flip_leaves_every_frozen_w1_decision_unchanged(self):
        flipped_run = flip_w2_labels(self.grid_run)
        flipped, _ = r4.run_replay(flipped_run, CREDITCARD, self.calibrators, self.sections["champion_record"],
                                   n_replicates=B, expected_w1_end=None)
        self.assertEqual(r4._normalized(flipped["frozen_w1_decisions"]),
                         r4._normalized(self.replay["frozen_w1_decisions"]))
        self.assertEqual(r4._normalized(flipped["replay_champion"]), r4._normalized(self.replay["replay_champion"]))
        # ... while the W2 measurement does change (the flip reached W2)
        self.assertNotEqual(flipped["by_family"]["LR"]["hyperparameters_and_ap"]["q1_average_precision_w2"],
                            self.replay["by_family"]["LR"]["hyperparameters_and_ap"]["q1_average_precision_w2"])
        self.assertTrue(self.replay["safeguards"]["w2_label_flip"]["frozen_w1_decisions_unchanged"])

    def test_changing_replay_outputs_leaves_the_recorded_champion_unchanged(self):
        before = copy.deepcopy(self.sections["champion_record"])
        tampered = copy.deepcopy(self.replay)
        tampered["replay_champion"]["replay_champion_family"] = "hist_gradient_boosting"
        tampered["replay_champion"]["replay_champion_config_id"] = "HGB-01"
        tampered["champion_agreement"]["same_family"] = False
        for name in ("LR", "HGB"):
            tampered["by_family"][name]["hyperparameters_and_ap"]["q1_average_precision_w2"] = 0.0
        for replay in (self.replay, tampered):
            results = r4.assemble_results(self.sections, replay)
            self.assertEqual(results["champion_record"], before)
            self.assertEqual(results["champion_record"]["champion_config_id"], "LR-10")
            self.assertIn(r4.REPLAY_KEY, results)
            self.assertNotIn("champion_record", results[r4.REPLAY_KEY])
        # the champion is a function of the 5B-3 record alone
        self.assertEqual(r4.champion_record(self.phase5b3)["champion_config_id"], "LR-10")

    def test_flipping_w2_labels_leaves_the_recorded_champion_unchanged(self):
        flipped, _ = r4.run_replay(flip_w2_labels(self.grid_run), CREDITCARD, self.calibrators,
                                   self.sections["champion_record"], n_replicates=B, expected_w1_end=None)
        self.assertEqual(r4.assemble_results(self.sections, flipped)["champion_record"],
                         self.sections["champion_record"])

    def test_labels_disclosure_and_presentation(self):
        results = r4.assemble_results(self.sections, self.replay)
        self.assertEqual(ev.missing_evidence_classes(results, r4.EVIDENCE_SECTIONS + (r4.REPLAY_KEY,)), [])
        self.assertEqual(ev.scenario_violations(results), [])
        self.assertEqual(self.replay["heading"], "temporal-transfer diagnostic (does not affect the champion)")
        text = " ".join(self.replay["statements"])
        self.assertIn("NOT the full-validation champion", text)
        self.assertIn("cannot separate", text)
        hyper = self.replay["by_family"]["LR"]["hyperparameters_and_ap"]
        keys = list(hyper)
        self.assertLess(keys.index("q1_average_precision_w2"), keys.index("q3_range_stratified_iid"))
        self.assertLess(keys.index("q3_range_stratified_iid"), keys.index("retrospective_oracle_not_deployable"))
        dumps_strict(results)

    def test_queue_on_w2_excludes_the_4h_sla(self):
        queue = self.replay["queue_w2"]
        self.assertEqual(queue["sla_hours"], [1, 2])
        for row in queue["by_model"]["LR"]["scenarios"]:
            self.assertIn("leave_one_burst_out", row)
            self.assertLessEqual(row["sla_hours"], 2)


class TestFastPathsMatchReferenceCode(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        n = 1_500
        self.scores = np.round(rng.normal(size=n), 2)
        self.y = rng.random(n) < 0.03
        self.times = np.sort(rng.integers(0, 9_000, n)).astype(float)
        self.pos = np.arange(n)
        self.ranked = rp.Ranked(self.scores, self.y, self.times, self.pos)

    def test_threshold_selection_equals_the_reference_d3_rule(self):
        w = np.random.default_rng(2).integers(0, 3, len(self.y)).astype(float)
        for weights in (None, w):
            fast = rp.select_thresholds(self.ranked.curve(weights), [5, 20, 500])
            ref = [ct.select_cost_threshold(self.y, self.scores, r, weights=weights)["threshold"] for r in (5, 20, 500)]
            self.assertEqual(fast, ref)

    def test_kth_threshold_equals_fixed_k_and_the_expanded_sample(self):
        for k in (13, 50):
            fk = fixed_k_metrics(self.y, self.scores, self.times, self.pos, k)
            order = np.lexsort((self.pos, self.times, -self.scores))
            self.assertEqual(self.ranked.kth_threshold(k), self.scores[order[k - 1]])
            self.assertGreaterEqual(fk["ties"]["n_tied_at_boundary"], 1)
        w = np.random.default_rng(4).integers(0, 3, len(self.y))
        expanded = np.sort(np.repeat(self.scores, w))[::-1]
        self.assertEqual(self.ranked.kth_threshold(40, w), expanded[39])

    def test_counts_at_matches_brute_force(self):
        w = np.random.default_rng(5).integers(0, 3, len(self.y)).astype(float)
        cum = self.ranked.cumulative(w)
        for t in (None, 0.0, 1.5, 9.0, float(self.scores.min())):
            alerts, tp = self.ranked.counts_at(t, cum)
            mask = ct.alerted(self.scores, t)
            self.assertEqual((alerts, tp), (float(w[mask].sum()), float(w[mask & self.y].sum())))


class TestReplayHelpers(unittest.TestCase):
    def test_bursts_use_gaps_of_at_most_300_seconds(self):
        times = np.array([0, 100, 400, 701, 702, 2000, 50], dtype=float)
        y = np.array([1, 1, 1, 1, 0, 1, 0], bool)
        bursts = rp.fraud_bursts(times, y)
        self.assertEqual([b.tolist() for b in bursts], [[0, 1, 2], [3], [5]])  # 400 -> 701 is 301 s

    def test_materiality_band(self):
        band = {"lower_2_5": 0.0, "upper_97_5": 0.05}
        self.assertFalse(rp.materiality(0.03, band)["material"])
        self.assertTrue(rp.materiality(0.08, band)["material"])
        self.assertEqual(rp.materiality(0.1, {"status": "not estimable"})["status"], "not estimable")

    def test_stratified_weights_keep_class_counts(self):
        y = np.array([1, 0, 0, 1, 0, 0, 0], bool)
        w = rp.stratified_weights(np.random.default_rng(0), y)
        self.assertEqual((w[y].sum(), w[~y].sum()), (2, 5))

    def test_ten_minute_blocks_give_16_units_per_real_window(self):
        self.assertEqual(len(block_edges(132_929, 142_280, 600)) - 1, 16)
        self.assertEqual(len(block_edges(142_281, 151_328, 600)) - 1, 16)

    def test_procedure_bootstrap_is_reproducible(self):
        run = synthetic_grid_run()
        w1, w2 = r4.build_windows(run, CREDITCARD, expected_w1_end=None)
        configurations = [{k: f[k] for k in ("config_id", "family", "params")} for f in run["fitted"].values()]
        calibrators = r4.fit_calibrators(run, CREDITCARD, list(run["fitted"]))
        a = rp.procedure_bootstrap("logistic_regression", configurations, w1, w2, calibrators, [5, 50], [13], 10, 0)
        b = rp.procedure_bootstrap("logistic_regression", configurations, w1, w2, calibrators, [5, 50], [13], 10, 0)
        self.assertEqual(r4._normalized(a), r4._normalized(b))
        self.assertEqual(sum(a["selection_frequency"].values()) + a["n_dropped_zero_fraud"], 10)


@unittest.skipUnless(RESULTS_4.is_file() and RESULTS_3.is_file(), "recorded result files absent")
class TestRecordedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r4 = json.loads(RESULTS_4.read_text())
        cls.r3 = json.loads(RESULTS_3.read_text())

    def test_recorded_champion_equals_phase5b3(self):
        rec = self.r4["champion_record"]
        self.assertEqual(rec["champion_config_id"], self.r3["champion_decision"]["champion_config_id"])
        self.assertEqual(rec["champion_config_id"], "LR-10")

    def test_recorded_file_is_disclosed_and_within_the_size_target(self):
        self.assertEqual(ev.scenario_violations(self.r4), [])
        self.assertLessEqual(RESULTS_4.stat().st_size, 5 * 1024 * 1024)
        self.assertEqual(self.r4["provenance"]["dataset"]["status"], "ok")
        self.assertEqual(self.r4["provenance"]["environment"]["numpy"], "2.3.2")
        text = RESULTS_4.read_text()
        for symbol in ("$", "€", "£", "¥"):
            self.assertNotIn(symbol, text)

    def test_recorded_replay_is_separate_and_safeguarded(self):
        if r4.REPLAY_KEY not in self.r4:
            self.skipTest("part B not yet recorded")
        replay = self.r4[r4.REPLAY_KEY]
        self.assertTrue(replay["safeguards"]["w2_label_flip"]["frozen_w1_decisions_unchanged"])
        self.assertEqual(replay["windows"]["window_1"]["time"], [132_929, 142_280])
        self.assertEqual(replay["windows"]["window_2"]["time"], [142_281, 151_328])


if __name__ == "__main__":
    unittest.main()
