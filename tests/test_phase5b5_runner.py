"""Tests for the Phase 5B-5 guarded test runner and freeze builder, on synthetic data only.

The synthetic frame spans the whole 0-172,792 s range, so it has a synthetic
"test" period. Only LR-10 and HGB-14 are fitted, on synthetic rows. The real
dataset is never read here; the end-to-end test points the runner at a
synthetic CSV, which the dataset SHA-256 hard stop must reject.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.config import CREDITCARD
from src.data.split import VALIDATION_END_TIME
from src.data.temporal_windows import split_two_time_windows
from src.evaluation import cost_thresholds as ct
from src.evaluation import evidence_labels as ev
from src.evaluation import calibration as cal
from src.models import phase5_grid as grid
from src.models import phase5b2_experiments as px
from src.models import phase5b5_freeze as fz
from src.models import phase5b5_guard as gd
from src.models import run_phase5b5_test as r5
from src.models.phase4_continuity import score_diagnostics
from src.models.phase5_settings import pre_registered_configuration
from src.models.phase5b5_plan import (
    D7_WORDING, FINAL_RESULTS_PATH, LABEL_FREE_STAGE_PATH, MANIFEST_PATH, PINNED_DEVELOPMENT_FILES,
)
from src.reproducibility import manifest as mf
from src.reproducibility.dataset import sha256_file
from tests.test_phase5b2_grid import synthetic_frame

SMALL = r5.Replicates(conditional_primary=30, conditional_sensitivity=20, calibration_evaluation=30,
                      iid_continuity=20)
_CACHE: dict = {}


def synthetic_setup() -> dict:
    """Synthetic frame, the two selected fits and development records that describe them faithfully."""
    if _CACHE:
        return _CACHE
    df = synthetic_frame(n=9_000, seed=1)
    dev = df[df["Time"] <= VALIDATION_END_TIME]
    fit_rows, cal_rows, validation, _, _ = r5.split_rows(dev, CREDITCARD)
    configs = {c["config_id"]: c for c in grid.grid_configurations()}
    ops = pre_registered_configuration()["operations"]
    y_val, y_cal = validation["Class"].to_numpy(), cal_rows["Class"].to_numpy().astype(bool)
    t_val, pos_val = validation["Time"].to_numpy(), validation.index.to_numpy()
    windows = split_two_time_windows(validation["Time"]).labels.astype(str).to_numpy()
    hours = (int(t_val.max()) - int(t_val.min()) + 1) / 3600.0
    grid_file, calibrators, edges, thresholds = {"configurations": {}}, {}, {}, {}
    for cid, label in (("LR-10", "LR"), ("HGB-14", "HGB")):
        f = grid.fit_configuration(configs[cid], fit_rows, cal_rows, validation, CREDITCARD)
        s_val = f["scores"]["validation"]["decision_function"]
        track = px.evaluate_track(s_val, y_val, t_val, pos_val, windows, ops["fixed_k"], ops["fixed_k_windows"], 1)
        grid_file["configurations"][cid] = {
            "family": f["family"], "params": f["params"], "fit": {"effective_params": f["fit_info"]["effective_params"]},
            "tracks": {"track_b_primary": r5._normalized(track)},
            "t_cal_scores": {"decision_function": r5._normalized(score_diagnostics(f["scores"]["t_cal"]["decision_function"]))}}
        c = cal.primary_calibrator(f["scores"]["t_cal"]["decision_function"], y_cal, True)
        calibrators[label] = c
        edges[label] = cal.k_derived_score_edges(s_val, t_val, pos_val, ops["fixed_k"])
        thresholds[cid] = {"review_cost": ct.per_r_thresholds(y_val.astype(bool), s_val, c, ops["review_cost_ratio_R"],
                                                              hours)}
    selected = {grid.LR: "LR-10", grid.HGB: "HGB-14"}
    phase5b3 = {
        "selection_continuity": {"selected": selected, "recorded_phase5b2_grid": {"recorded_selected": selected}},
        "champion_decision": {"champion": grid.LR, "challenger": grid.HGB, "champion_config_id": "LR-10",
                              "challenger_config_id": "HGB-14"},
        "calibration": {"calibrators": {k: {"sigmoid_c_a": v} for k, v in calibrators.items()},
                        "k_derived_edges": {"edges": edges},
                        "evaluation": {k: {"sigmoid_c_a": {"validation": {"observed_expected": {"ratio": 1.2}}}}
                                       for k in ("LR", "HGB")}}}
    phase5b4 = {"champion_record": {"champion_config_id": "LR-10"},
                "calibrators": {"selected_pair_check": {"LR-10": {"A": calibrators["LR"]["A"],
                                                                  "B": calibrators["LR"]["B"]},
                                                        "HGB-14": {"A": calibrators["HGB"]["A"],
                                                                   "B": calibrators["HGB"]["B"]}}},
                "step5_per_r_thresholds": {"by_model": thresholds},
                "data": {"validation": {"duration_hours": hours}}}
    files = {PINNED_DEVELOPMENT_FILES[0][0]: r5._normalized(grid_file),
             PINNED_DEVELOPMENT_FILES[1][0]: r5._normalized(phase5b3),
             PINNED_DEVELOPMENT_FILES[2][0]: r5._normalized(phase5b4)}
    manifest = mf.freeze_manifest_template()
    manifest["status"] = "frozen"
    decisions = fz.frozen_decisions(*(files[p] for p, _ in PINNED_DEVELOPMENT_FILES[:3]))
    decisions["reliability_k_derived_edges"]["test"] = mf.TEST_K_EDGES_RULE
    decisions["development_results_files"] = [{"path": p, "sha256": "a" * 64, "role": r}
                                              for p, r in PINNED_DEVELOPMENT_FILES]
    manifest["validation_stage_decisions"] = r5._normalized(decisions)
    _CACHE.update(df=df, files=files, manifest=manifest)
    return _CACHE


def run_execute(df=None, manifest=None, files=None, sealed_patch=None):
    """execute() in a temporary root with a fresh lock; returns (results or exception, root, lock, tmp)."""
    setup = synthetic_setup()
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    lock = gd.RunLock(root)
    lock.begin({"kind": "first_attempt"})
    try:
        out = r5.execute((df if df is not None else setup["df"]).copy(), CREDITCARD,
                         copy.deepcopy(manifest or setup["manifest"]), copy.deepcopy(files or setup["files"]),
                         lock, root, {"manifest_blob_sha256": "synthetic"}, SMALL, expect_frozen_bounds=False)
    except Exception as error:  # noqa: BLE001 - returned for the assertions
        out = error
    return out, root, lock, tmp


class TestFreezeBuilder(unittest.TestCase):
    def test_builder_decisions_validate_as_frozen(self):
        m = copy.deepcopy(synthetic_setup()["manifest"])
        m["provenance"].update(git_commit="0" * 40, git_dirty=False, created_at_utc="x", frozen_at_utc="x")
        m["environment"] = {"python": "synthetic", "packages": {}}
        m["dataset"]["observed_sha256"] = m["dataset"]["expected_sha256"]
        self.assertEqual(mf.validate_freeze_manifest(m), [])
        self.assertEqual(mf.acknowledgement_state(m), "empty")

    def test_inconsistent_records_are_refused(self):
        files = synthetic_setup()["files"]
        g, b3, b4 = (copy.deepcopy(files[p]) for p, _ in PINNED_DEVELOPMENT_FILES[:3])
        b4["calibrators"]["selected_pair_check"]["LR-10"]["A"] += 1e-12
        with self.assertRaises(fz.FreezeError):
            fz.frozen_decisions(g, b3, b4)
        g, b3, b4 = (copy.deepcopy(files[p]) for p, _ in PINNED_DEVELOPMENT_FILES[:3])
        b3["champion_decision"]["champion_config_id"] = "LR-01"
        with self.assertRaises(fz.FreezeError):
            fz.frozen_decisions(g, b3, b4)
        g, b3, b4 = (copy.deepcopy(files[p]) for p, _ in PINNED_DEVELOPMENT_FILES[:3])
        b4["step5_per_r_thresholds"]["by_model"]["HGB-14"]["review_cost"][0]["bayes"]["probability_threshold"] = 0.3
        with self.assertRaises(fz.FreezeError):
            fz.frozen_decisions(g, b3, b4)

    def test_builder_refuses_a_dirty_tree(self):
        with mock.patch.object(fz, "git_state", return_value={"commit": "0" * 40, "dirty": True}):
            with self.assertRaises(fz.FreezeError):
                fz.build_freeze_manifest()


class TestExecuteSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results, cls.root, cls.lock, cls.tmp = run_execute()
        if isinstance(cls.results, Exception):
            raise cls.results

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_sections_are_labelled_and_scenarios_disclosed(self):
        self.assertEqual(ev.missing_evidence_classes(self.results, r5.EVIDENCE_SECTIONS), [])
        self.assertEqual(ev.scenario_violations(self.results), [])
        text = mf.dumps_strict(self.results)
        for symbol in ("$", "€", "£", "¥"):
            self.assertNotIn(symbol, text)
        self.assertEqual(mf.find_absolute_paths(self.results), [])

    def test_headline_leads_and_holds_exactly_the_d11_items(self):
        self.assertEqual(list(self.results)[0], "headline")
        h = self.results["headline"]
        self.assertEqual([k for k in h if k.startswith("H")],
                         ["H1_lr10_average_precision", "H2_lr10_precision_recall_at_k",
                          "H3_paired_delta_ap_hgb_minus_lr"])
        h1 = h["H1_lr10_average_precision"]
        self.assertEqual(h1["config_id"], "LR-10")
        self.assertEqual(h1["average_precision"], self.results["ranking"]["average_precision"]["LR-10"])
        lower, upper = h1["cbb_15_min_95"]
        self.assertLessEqual(lower, upper)
        self.assertEqual([r["k"] for r in h["H2_lr10_precision_recall_at_k"]["rows"]], [50, 100])
        for row in h["H2_lr10_precision_recall_at_k"]["rows"]:
            self.assertLessEqual(row["tie_range_tp"][0], row["tp"])
            self.assertLessEqual(row["tp"], row["tie_range_tp"][1])
        h3 = h["H3_paired_delta_ap_hgb_minus_lr"]
        self.assertEqual(sorted(h3["cbb_envelope_95_by_block_minutes"], key=int), ["10", "15", "30"])
        self.assertEqual(h3["statement"], D7_WORDING)
        self.assertIn("cannot change the champion", h3["label"])

    def test_champion_comes_from_the_manifest(self):
        record = self.results["champion_record"]
        self.assertEqual((record["champion_config_id"], record["challenger_config_id"]), ("LR-10", "HGB-14"))
        self.assertEqual(record["statement"], D7_WORDING)

    def test_lock_and_label_free_file(self):
        attempt = self.lock.last_attempt()
        self.assertEqual(attempt["state"], gd.LABELS_JOINED)
        path = self.root / LABEL_FREE_STAGE_PATH
        self.assertEqual(attempt["label_free_sha256"], sha256_file(path))
        self.assertEqual(self.results["label_free_stage_record"]["sha256"], attempt["label_free_sha256"])
        stage = json.loads(path.read_text())
        self.assertNotIn("Class", path.read_text())
        self.assertEqual(stage["manifest_blob_sha256"], "synthetic")

    def test_twelve_queue_scenarios_with_ranges_and_cf4(self):
        scenarios = self.results["time_based_queue"]["scenarios"]
        self.assertEqual(len(scenarios), 12)
        for s in scenarios:
            self.assertEqual(set(s["by_model"]), {"LR-10", "HGB-14", r5.ORACLE})
            self.assertIn("leave_one_15min_block_out", s["by_model"]["LR-10"])
            self.assertIn("leave_one_burst_out", s["by_model"]["LR-10"])
            self.assertEqual(s["weakly_identified"], s["sla_hours"] == 4)
            self.assertEqual(s["cf4_frauds_caught_hgb_minus_lr"],
                             s["by_model"]["HGB-14"]["point"]["tp"] - s["by_model"]["LR-10"]["point"]["tp"])

    def test_cost_at_frozen_thresholds_only(self):
        frozen = synthetic_setup()["manifest"]["validation_stage_decisions"]["empirical_thresholds_per_cost_ratio"]
        for family, cid in ((grid.LR, "LR-10"), (grid.HGB, "HGB-14")):
            rows = self.results["cost"]["by_model"][cid]
            self.assertEqual([r["R"] for r in rows], [r["R"] for r in frozen[family]])
            for row, f in zip(rows, frozen[family]):
                e = row["empirical_threshold_frozen_on_validation"]
                self.assertEqual(e["threshold_decision_function"], f["threshold_decision_function"])
                self.assertIn("range", e["leave_one_burst_out"])
                self.assertIn("cf3_empirical_minus_bayes", row)
        def keys(obj):
            if isinstance(obj, dict):
                return set(obj) | {k for v in obj.values() for k in keys(v)}
            if isinstance(obj, list):
                return {k for v in obj for k in keys(v)}
            return set()
        found = [k for k in keys(self.results) if ("regret" in k or "optimum" in k) and k != "no_test_optimum"]
        self.assertEqual(found, [])  # D4: no retrospective test optimum; only the rule's own label

    def test_carry_forward_checks_present(self):
        cf = self.results["carry_forward_checks"]
        for key in ("CF1_alert_volume_drift", "CF2_lr_selection_instability", "CF3_under_prediction",
                    "CF4_operational_equivalence"):
            self.assertIn(key, cf)
        drift = self.results["label_free_stage_record"]["cf1_alert_volume_drift"]
        self.assertEqual([r["k"] for r in drift["at_validation_score_at_k"]["LR-10"]],
                         pre_registered_configuration()["operations"]["fixed_k"])
        self.assertEqual(cf["CF3_under_prediction"]["observed_expected"]["LR"]["validation_observed_expected"], 1.2)

    def test_calibration_uses_the_frozen_sigmoid_only(self):
        block = self.results["calibration"]
        self.assertIn("D9", block["method"])
        self.assertEqual(set(block["by_model"]), {"LR", "HGB"})
        for label in ("LR", "HGB"):
            test = block["by_model"][label]["test"]
            self.assertIn("reliability_k_derived_bins", test)
            self.assertIn("reliability_decade_bins", test)
        self.assertNotIn("isotonic", mf.dumps_strict(block))


class TestLabelSafeguards(unittest.TestCase):
    def test_labels_are_sealed_during_the_label_free_stage(self):
        seen = {}
        original_stage, original_split = r5.label_free_stage, r5.split_and_seal

        def split_spy(df, config):
            split = original_split(df, config)
            seen["sealed"] = split["test_labels"]
            return split

        def stage_spy(*args, **kwargs):
            sealed = seen["sealed"]
            seen["revealed_during_stage"] = sealed.revealed
            with self.assertRaises(gd.LabelAccessError):
                np.asarray(sealed)
            return original_stage(*args, **kwargs)

        with mock.patch.object(r5, "split_and_seal", split_spy), mock.patch.object(r5, "label_free_stage", stage_spy):
            out, _, lock, tmp = run_execute()
        tmp.cleanup()
        if isinstance(out, Exception):
            raise out
        self.assertFalse(seen["revealed_during_stage"])
        self.assertTrue(seen["sealed"].revealed)

    def test_no_metric_without_the_unsealing_step(self):
        with mock.patch.object(gd.SealedLabels, "reveal", side_effect=gd.LabelAccessError("blocked")):
            out, root, lock, tmp = run_execute()
        self.assertIsInstance(out, gd.LabelAccessError)
        self.assertTrue((root / LABEL_FREE_STAGE_PATH).is_file())
        self.assertEqual(lock.last_attempt()["state"], gd.LABELS_JOINED)
        tmp.cleanup()

    def test_label_permutation_leaves_the_label_free_stage_unchanged(self):
        setup = synthetic_setup()
        df = setup["df"].copy()
        test_rows = df["Time"].to_numpy() > VALIDATION_END_TIME
        labels = df.loc[test_rows, "Class"].to_numpy()
        df.loc[test_rows, "Class"] = np.random.default_rng(7).permutation(1 - labels)
        first, root_a, _, tmp_a = run_execute()
        second, root_b, _, tmp_b = run_execute(df=df)
        try:
            for out in (first, second):
                if isinstance(out, Exception):
                    raise out
            self.assertEqual((root_a / LABEL_FREE_STAGE_PATH).read_bytes(), (root_b / LABEL_FREE_STAGE_PATH).read_bytes())
            self.assertNotEqual(first["ranking"]["average_precision"], second["ranking"]["average_precision"])
        finally:
            tmp_a.cleanup()
            tmp_b.cleanup()


class TestHardStops(unittest.TestCase):
    def assert_stopped_before_test_scoring(self, out, root, lock):
        self.assertIsInstance(out, r5.HardStop)
        self.assertFalse((root / LABEL_FREE_STAGE_PATH).exists())
        self.assertEqual(lock.last_attempt()["state"], gd.STARTED)

    def test_recorded_grid_mismatch(self):
        files = copy.deepcopy(synthetic_setup()["files"])
        g = files[PINNED_DEVELOPMENT_FILES[0][0]]
        g["configurations"]["HGB-14"]["tracks"]["track_b_primary"]["validation"]["average_precision"] += 1e-15
        out, root, lock, tmp = run_execute(files=files)
        self.assert_stopped_before_test_scoring(out, root, lock)
        tmp.cleanup()

    def test_t_cal_summary_mismatch(self):
        files = copy.deepcopy(synthetic_setup()["files"])
        files[PINNED_DEVELOPMENT_FILES[0][0]]["configurations"]["LR-10"]["t_cal_scores"]["decision_function"][
            "n_unique"] = -1
        out, root, lock, tmp = run_execute(files=files)
        self.assert_stopped_before_test_scoring(out, root, lock)
        tmp.cleanup()

    def test_calibrator_mismatch(self):
        manifest = copy.deepcopy(synthetic_setup()["manifest"])
        manifest["validation_stage_decisions"]["calibration"][grid.LR]["A"] += 1e-12
        out, root, lock, tmp = run_execute(manifest=manifest)
        self.assert_stopped_before_test_scoring(out, root, lock)
        tmp.cleanup()

    def test_effective_parameter_mismatch(self):
        manifest = copy.deepcopy(synthetic_setup()["manifest"])
        manifest["validation_stage_decisions"]["selected_configurations"][grid.HGB]["effective_params"][
            "max_iter"] = 100
        out, root, lock, tmp = run_execute(manifest=manifest)
        self.assert_stopped_before_test_scoring(out, root, lock)
        tmp.cleanup()

    def test_champion_pair_differs_from_the_plan(self):
        manifest = copy.deepcopy(synthetic_setup()["manifest"])
        manifest["validation_stage_decisions"]["champion_config_id"] = "LR-01"
        out, root, lock, tmp = run_execute(manifest=manifest)
        self.assert_stopped_before_test_scoring(out, root, lock)
        tmp.cleanup()

    def test_frozen_test_bounds_are_enforced(self):
        setup = synthetic_setup()
        tmp = tempfile.TemporaryDirectory()
        lock = gd.RunLock(Path(tmp.name))
        lock.begin({"kind": "first_attempt"})
        with self.assertRaises(r5.HardStop):
            r5.execute(setup["df"].copy(), CREDITCARD, copy.deepcopy(setup["manifest"]), copy.deepcopy(setup["files"]),
                       lock, Path(tmp.name), {"manifest_blob_sha256": "synthetic"}, SMALL, expect_frozen_bounds=True)
        self.assertFalse((Path(tmp.name) / LABEL_FREE_STAGE_PATH).exists())
        tmp.cleanup()


class TestGuardedRunEndToEnd(unittest.TestCase):
    """Preconditions pass in a synthetic repository; the dataset SHA-256 hard stop rejects synthetic data."""

    def test_dataset_mismatch_fails_before_any_split_and_allows_a_logged_rerun(self):
        from tests.test_phase5b5_guard import Repo
        repo = Repo().ready()
        outside = tempfile.TemporaryDirectory()
        try:
            csv = Path(outside.name) / "synthetic.csv"
            synthetic_setup()["df"].head(50).to_csv(csv, index=False)
            config = dataclasses.replace(CREDITCARD, path=csv)
            with mock.patch.object(r5, "execute", side_effect=AssertionError("must not be reached")):
                with self.assertRaises(r5.HardStop):
                    r5.guarded_run(root=repo.root, config=config)
            attempt = gd.RunLock(repo.root).last_attempt()
            self.assertEqual((attempt["state"], attempt["failed_after"]), (gd.FAILED, gd.STARTED))
            self.assertIn("Dataset SHA-256", attempt["error"])
            self.assertFalse((repo.root / FINAL_RESULTS_PATH).exists())
            with self.assertRaises(gd.Refusal):
                r5.guarded_run(root=repo.root, config=config)  # no reason given
            with self.assertRaises(r5.HardStop):
                r5.guarded_run(root=repo.root, config=config, rerun_reason="synthetic rerun")
            self.assertEqual(len(gd.RunLock(repo.root).read()["attempts"]), 2)
        finally:
            repo.cleanup()
            outside.cleanup()


if __name__ == "__main__":
    unittest.main()
