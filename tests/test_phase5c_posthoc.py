"""Tests for the Phase 5C post-hoc missed-fraud analysis (synthetic data only).

The verification gate must pass on a faithful synthetic run and stop, before
any label is released, on every mismatch. The analysis must never be imported
by model, threshold or manifest code.
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.config import CREDITCARD, PROJECT_ROOT
from src.analysis import phase5c_missed_frauds as pc
from src.models import phase5_grid as grid
from src.models import run_phase5b5_test as r5
from src.models.phase5b5_plan import FINAL_RESULTS_PATH, LABEL_FREE_STAGE_PATH, MANIFEST_PATH, RUN_LOCK_PATH
from tests.test_phase5b5_runner import run_execute, synthetic_setup


class TestPosthocSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        results, root, _, cls.tmp = run_execute()
        if isinstance(results, Exception):
            raise results
        cls.final = r5._normalized(results)
        cls.label_free = json.loads((root / LABEL_FREE_STAGE_PATH).read_text())
        cls.setup = synthetic_setup()
        cls.out = cls.analyse()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def analyse(cls, manifest=None, label_free=None, final=None):
        return pc.analyse(cls.setup["df"].copy(), CREDITCARD, copy.deepcopy(manifest or cls.setup["manifest"]),
                          copy.deepcopy(cls.setup["files"]), copy.deepcopy(label_free or cls.label_free),
                          copy.deepcopy(final or cls.final), expect_frozen_bounds=False)

    def test_gate_passes_and_output_is_labelled_post_hoc(self):
        self.assertEqual(self.out["label"], "post-hoc, exploratory, after test results were seen")
        self.assertTrue(self.out["verification_gate"]["passed"])
        self.assertIn("future-work", self.out["role"])

    def test_groups_partition_the_frauds_and_follow_the_definition(self):
        test = self.out["test"]
        for block, k in ((test["primary"], 500), (test["secondary"], 100)):
            self.assertEqual(block["missed_by_both"]["n"] + block["caught_by_at_least_one"]["n"], test["n_frauds"])
            expected = sum(all(r > k for r in row["rank"].values()) for row in test["frauds"])
            self.assertEqual(block["missed_by_both"]["n"], expected)
        self.assertEqual(len(test["frauds"]), test["n_frauds"])

    def test_precision_recall_points_match_the_recorded_ap(self):
        for cid, points in self.out["test"]["precision_recall_points"].items():
            self.assertAlmostEqual(points[-1][0], 1.0)
            ap = sum(p for _, p in points) / len(points)  # AP = mean precision at each fraud (no ties)
            self.assertAlmostEqual(ap, self.final["ranking"]["average_precision"][cid], places=12)

    def assert_stopped_without_labels(self, **kwargs):
        with mock.patch.object(pc.HeldLabels, "release", side_effect=AssertionError("labels released")):
            with self.assertRaises(pc.VerificationStop):
                self.analyse(**kwargs)

    def test_changed_label_free_hash_stops_before_labels(self):
        stage = copy.deepcopy(self.label_free)
        stage["models"]["LR-10"]["fixed_k_reviewed_sets"][0]["positions_sha256"] = "0" * 64
        self.assert_stopped_without_labels(label_free=stage)

    def test_changed_calibrator_stops_before_labels(self):
        manifest = copy.deepcopy(self.setup["manifest"])
        manifest["validation_stage_decisions"]["calibration"][grid.LR]["A"] += 1e-12
        self.assert_stopped_without_labels(manifest=manifest)

    def test_changed_final_ap_or_tp_stops(self):
        final = copy.deepcopy(self.final)
        final["ranking"]["average_precision"]["HGB-14"] += 1e-15
        with self.assertRaises(pc.VerificationStop):
            self.analyse(final=final)
        final = copy.deepcopy(self.final)
        final["fixed_k"]["by_model"]["LR-10"][1]["tp"] += 1
        with self.assertRaises(pc.VerificationStop):
            self.analyse(final=final)


class TestPosthocIsolation(unittest.TestCase):
    def test_no_frozen_pipeline_module_imports_the_analysis(self):
        for folder in ("src/models", "src/evaluation", "src/reproducibility", "src/data", "src/features"):
            for path in (PROJECT_ROOT / folder).glob("*.py"):
                self.assertNotIn("src.analysis", path.read_text(), path.name)

    def test_run_refuses_unless_the_final_run_is_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative in (FINAL_RESULTS_PATH, LABEL_FREE_STAGE_PATH, MANIFEST_PATH):
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_text("{}")
            (root / RUN_LOCK_PATH).write_text(json.dumps({"state": "labels_joined", "attempts": []}))
            with self.assertRaises(pc.VerificationStop):
                pc.run(root)



class TestVerifyFinal(unittest.TestCase):
    """The read-only consistency check of the committed final test record (no data read)."""

    def test_committed_record_is_consistent(self):
        from src.reproducibility.verify_final import verify
        if not (PROJECT_ROOT / RUN_LOCK_PATH).is_file():
            self.skipTest("final test record not present")
        self.assertEqual(verify(), [])

    def test_a_changed_result_file_is_detected(self):
        import shutil
        from src.reproducibility.verify_final import verify
        if not (PROJECT_ROOT / RUN_LOCK_PATH).is_file():
            self.skipTest("final test record not present")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative in (MANIFEST_PATH, RUN_LOCK_PATH, LABEL_FREE_STAGE_PATH, FINAL_RESULTS_PATH):
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(PROJECT_ROOT / relative, root / relative)
            self.assertEqual(verify(root), [])
            with open(root / FINAL_RESULTS_PATH, "a") as handle:
                handle.write(" ")
            self.assertTrue(any("final results" in p for p in verify(root)))


if __name__ == "__main__":
    unittest.main()
