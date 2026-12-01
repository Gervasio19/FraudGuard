"""Tests for dataset integrity, manifests, result-size policy and path portability (Phase 5B-0).

The dataset check is exercised on temporary files only. No test here reads
the real dataset, fits a model or scores anything.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.config import CREDITCARD, PROJECT_ROOT
from src.models.phase5_settings import pre_registered_configuration
from src.reproducibility import dataset, manifest

PERSONAL_PATH_MARKERS = ("/" + "Users/", "/" + "home/", "C:" + "\\Users")


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


class TestDatasetCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sha256_of_known_bytes(self):
        path = _write(self.dir / "x.csv", b"abc")
        self.assertEqual(dataset.sha256_file(path),
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_missing_mismatch_and_ok(self):
        missing = dataset.verify_dataset(self.dir / "creditcard.csv")
        self.assertEqual(missing["status"], "missing")
        self.assertIsNone(missing["observed_sha256"])
        path = _write(self.dir / "creditcard.csv", b"Time,Class\n0,0\n")
        self.assertEqual(dataset.verify_dataset(path)["status"], "mismatch")
        with mock.patch.object(dataset, "EXPECTED_SHA256", dataset.sha256_file(path)):
            self.assertEqual(dataset.verify_dataset(path)["status"], "ok")

    def test_cli_exit_codes(self):
        path = self.dir / "creditcard.csv"
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(dataset.main(["--data", str(path)]), dataset.MISSING)
        self.assertIn("data/raw/creditcard.csv", out.getvalue())
        _write(path, b"changed")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(dataset.main(["--data", str(path)]), dataset.MISMATCH)
        with mock.patch.object(dataset, "EXPECTED_SHA256", dataset.sha256_file(path)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(dataset.main(["--data", str(path)]), dataset.OK)

    def test_record_never_contains_absolute_path(self):
        record = dataset.verify_dataset(self.dir / "creditcard.csv")
        self.assertEqual(record["path"], "creditcard.csv")
        self.assertEqual(manifest.find_absolute_paths(record), [])
        self.assertEqual(dataset.portable_path(CREDITCARD.path), "data/raw/creditcard.csv")

    def test_expected_fingerprint_matches_project_record(self):
        work_log = (PROJECT_ROOT / "docs" / "WORK_LOG.md").read_text()
        self.assertIn(dataset.EXPECTED_SHA256, work_log)


class TestJsonAndPaths(unittest.TestCase):
    def test_strict_json(self):
        text = manifest.dumps_strict({"a": math.nan, "b": [math.inf, 1.5], "c": "x"})
        self.assertEqual(json.loads(text), {"a": None, "b": [None, 1.5], "c": "x"})

    def test_absolute_path_detection(self):
        obj = {"ok": "data/raw/creditcard.csv", "posix": "/tmp/x", "win": "C:\\x\\y",
               "home": "~/x", "nested": [{"p": str(Path.home() / "f")}]}
        found = manifest.find_absolute_paths(obj)
        self.assertEqual(sorted(found), ["/home", "/nested/0/p", "/posix", "/win"])

    def test_project_paths_are_repository_relative(self):
        self.assertTrue(CREDITCARD.path.is_relative_to(PROJECT_ROOT))
        self.assertEqual(CREDITCARD.path.relative_to(PROJECT_ROOT).as_posix(), "data/raw/creditcard.csv")

    def test_no_personal_absolute_paths_in_code_or_onboarding_docs(self):
        files = [*PROJECT_ROOT.joinpath("src").rglob("*.py"), *PROJECT_ROOT.joinpath("tests").rglob("*.py"),
                 PROJECT_ROOT / "README.md", PROJECT_ROOT / "data" / "README.md",
                 PROJECT_ROOT / "requirements.txt", PROJECT_ROOT / "requirements-notebook.txt",
                 PROJECT_ROOT / "docs" / "result_storage_policy.md"]
        for path in files:
            text = path.read_text()
            for marker in PERSONAL_PATH_MARKERS:
                self.assertNotIn(marker, text, f"{path.relative_to(PROJECT_ROOT)} contains {marker!r}")


class TestResultSizePolicy(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(manifest.result_size_status(5_000_000), "ok")
        self.assertEqual(manifest.result_size_status(5_000_001), "over_target")
        self.assertEqual(manifest.result_size_status(10_000_000), "over_target")
        self.assertEqual(manifest.result_size_status(10_000_001), "over_hard_limit")

    def test_writer_enforces_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.json"
            self.assertEqual(manifest.write_result_json({"x": 1}, out)["status"], "ok")
            with self.assertRaises(ValueError):
                manifest.write_result_json({"path": "/abs/file"}, out)
            big = {"x": "a" * 10_000_100}
            with self.assertRaises(ValueError):
                manifest.write_result_json(big, out)
            written = manifest.write_result_json(big, out, size_exception_reason="synthetic test")
            self.assertEqual(written["status"], "over_hard_limit")
            mid = {"x": "a" * 6_000_000}
            self.assertEqual(manifest.write_result_json(mid, out)["status"], "over_target")

    def test_tracked_result_files_within_hard_limit(self):
        for path in sorted((PROJECT_ROOT / "reports").glob("*.json")):
            status = manifest.result_size_status(path.stat().st_size)
            self.assertNotEqual(status, "over_hard_limit", path.name)


class TestRequirements(unittest.TestCase):
    def test_core_requirements_exactly_pinned(self):
        requirements = manifest.parse_requirements(manifest.REQUIREMENTS_FILE)
        for name in ("numpy", "pandas", "scikit-learn", "scipy"):
            self.assertIn(name, requirements)
        for name, spec in requirements.items():
            self.assertTrue(spec.startswith("=="), f"{name} is not exactly pinned")

    def test_parser_skips_comments_and_includes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.txt"
            path.write_text("# c\n-r other.txt\nfoo==1.0  # note\n\nbar\n")
            self.assertEqual(manifest.parse_requirements(path), {"foo": "==1.0", "bar": ""})


class TestEnvironmentManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.built = manifest.environment_manifest(Path(self.tmp.name) / "creditcard.csv")

    def tearDown(self):
        self.tmp.cleanup()

    def test_contents(self):
        m = self.built
        for key in ("git", "python", "packages", "dataset", "seeds", "configuration"):
            self.assertIn(key, m)
        self.assertEqual(m["seeds"], pre_registered_configuration()["seeds"])
        self.assertEqual(m["configuration"]["pre_registered_configuration_sha256"],
                         manifest.canonical_sha256(pre_registered_configuration()))
        self.assertIn("scikit-learn", m["packages"])
        self.assertEqual(m["dataset"]["status"], "missing")

    def test_portable_and_strict(self):
        self.assertEqual(manifest.find_absolute_paths(self.built), [])
        json.loads(manifest.dumps_strict(self.built))

    def test_environment_manifest_is_valid(self):
        """The manifest file in the working tree (reports/environment_manifest.json)."""
        path = manifest.ENVIRONMENT_MANIFEST_PATH
        self.assertTrue(path.is_file())
        on_disk = json.loads(path.read_text())
        self.assertEqual(on_disk["manifest_type"], "fraudguard_environment_manifest")
        self.assertEqual(manifest.find_absolute_paths(on_disk), [])
        self.assertEqual(on_disk["seeds"], pre_registered_configuration()["seeds"])
        self.assertEqual(manifest.result_size_status(path.stat().st_size), "ok")

    def test_environment_manifest_matches_current_configuration(self):
        """The working-tree manifest records the hash of the current pre-registered configuration."""
        on_disk = json.loads(manifest.ENVIRONMENT_MANIFEST_PATH.read_text())
        self.assertEqual(on_disk["configuration"]["pre_registered_configuration_sha256"],
                         manifest.canonical_sha256(pre_registered_configuration()))


def synthetic_frozen_manifest(acknowledged: bool = False) -> dict:
    """A synthetic, fully populated schema-2 manifest. Every value is a placeholder, not a result."""
    from src.evaluation.cost_thresholds import bayes_logit_threshold
    from src.models.phase5b5_plan import PINNED_DEVELOPMENT_FILES

    ops = pre_registered_configuration()["operations"]
    r_grid = [float(r) for r in ops["review_cost_ratio_R"]]
    m = manifest.freeze_manifest_template()
    m["status"] = "frozen"
    m["provenance"].update(git_commit="0" * 40, git_dirty=False, created_at_utc="2000-01-01T00:00:00Z",
                           frozen_at_utc="2000-01-01T00:00:00Z")
    m["environment"] = {"python": "synthetic", "packages": {"numpy": "synthetic"}}
    m["dataset"]["observed_sha256"] = m["dataset"]["expected_sha256"]
    d = m["validation_stage_decisions"]
    d["selected_configurations"] = {
        "logistic_regression": {"config_id": "LR-10", "params": {"C": 1.0}, "effective_params": {"C": 1.0}},
        "hist_gradient_boosting": {"config_id": "HGB-14", "params": {"learning_rate": 0.1},
                                   "effective_params": {"learning_rate": 0.1}}}
    d["calibration"] = {"logistic_regression": {"status": "calibrated", "A": 1.0, "B": 0.0},
                        "hist_gradient_boosting": {"status": "uncalibrated", "A": None, "B": None}}
    d["champion"], d["champion_config_id"], d["challenger_config_id"] = "logistic_regression", "LR-10", "HGB-14"
    edges = [{"k": k, "score_at_k": 10.0 - i} for i, k in enumerate(ops["fixed_k"])]
    d["reliability_k_derived_edges"]["validation"] = {"logistic_regression": edges,
                                                      "hist_gradient_boosting": copy.deepcopy(edges)}
    rows = [{"R": r, "threshold_decision_function": 1.0, "review_none": False} for r in r_grid]
    d["empirical_thresholds_per_cost_ratio"] = {"logistic_regression": rows,
                                                "hist_gradient_boosting": copy.deepcopy(rows)}
    d["bayes_thresholds_per_cost_ratio"] = {
        "logistic_regression": [{"R": r, "probability_threshold": 1.0 / r,
                                 "calibrated_logit_threshold": bayes_logit_threshold(r)} for r in r_grid],
        "hist_gradient_boosting": {"status": manifest.NOT_AVAILABLE_UNCALIBRATED}}
    d["development_results_files"] = [{"path": p, "sha256": "a" * 64, "role": role}
                                      for p, role in PINNED_DEVELOPMENT_FILES]
    if acknowledged:
        m["provenance"].update(approved_by="synthetic mentor", approval_date="2000-01-02")
        m["test_scope_acknowledgement"].update(acknowledged=True, acknowledged_by="synthetic owner",
                                               date="2000-01-02")
    return m


class TestFreezeManifest(unittest.TestCase):
    """Schema 2 (Phase 5B-5, decision D1)."""

    def setUp(self):
        self.template = manifest.freeze_manifest_template()

    def _frozen(self, acknowledged: bool = False):
        return synthetic_frozen_manifest(acknowledged)

    def test_template_is_valid_template(self):
        self.assertEqual(self.template["status"], "template")
        self.assertEqual(self.template["schema_version"], 2)
        self.assertEqual(manifest.validate_freeze_manifest(self.template), [])

    def test_template_file_matches_code(self):
        """The template file in the working tree equals the code-generated template."""
        on_disk = json.loads(manifest.FREEZE_TEMPLATE_PATH.read_text())
        self.assertEqual(on_disk, json.loads(manifest.dumps_strict(self.template)))

    def test_template_holds_no_results(self):
        self.assertNotIn("results", self.template)
        decisions = self.template["validation_stage_decisions"]
        self.assertIsNone(decisions["champion"])
        self.assertTrue(all(v is None for v in decisions["selected_configurations"].values()))
        self.assertEqual(manifest.acknowledgement_state(self.template), "empty")

    def test_template_cannot_pass_as_frozen(self):
        m = copy.deepcopy(self.template)
        m["status"] = "frozen"
        self.assertNotEqual(manifest.validate_freeze_manifest(m), [])

    def test_synthetic_frozen_manifest_validates_with_empty_acknowledgement(self):
        m = self._frozen()
        self.assertEqual(manifest.acknowledgement_state(m), "empty")
        self.assertEqual(manifest.validate_freeze_manifest(m), [])
        problems = manifest.validate_freeze_manifest(m, require_acknowledgement=True)
        self.assertTrue(any("acknowledgment" in p for p in problems))

    def test_acknowledged_manifest_validates_for_the_runner(self):
        m = self._frozen(acknowledged=True)
        self.assertEqual(manifest.acknowledgement_state(m), "complete")
        self.assertEqual(manifest.validate_freeze_manifest(m, require_acknowledgement=True), [])

    def test_partial_or_malformed_acknowledgement_is_invalid(self):
        m = self._frozen()
        m["provenance"]["approved_by"] = "mentor"
        self.assertEqual(manifest.acknowledgement_state(m), "partial")
        self.assertNotEqual(manifest.validate_freeze_manifest(m), [])
        m = self._frozen(acknowledged=True)
        m["test_scope_acknowledgement"]["date"] = "1 Dec"
        self.assertEqual(manifest.acknowledgement_state(m), "partial")
        m = self._frozen(acknowledged=True)
        m["test_scope_acknowledgement"]["acknowledged"] = "yes"
        self.assertEqual(manifest.acknowledgement_state(m), "partial")

    def test_acknowledgement_only_diff_is_detected(self):
        frozen, acked = self._frozen(), self._frozen(acknowledged=True)
        self.assertEqual(manifest.differences_outside_acknowledgement(frozen, acked), [])
        tampered = copy.deepcopy(acked)
        tampered["validation_stage_decisions"]["empirical_thresholds_per_cost_ratio"]["logistic_regression"][0][
            "threshold_decision_function"] = 2.0
        self.assertEqual(manifest.differences_outside_acknowledgement(frozen, tampered),
                         ["/validation_stage_decisions/empirical_thresholds_per_cost_ratio/logistic_regression/0/"
                          "threshold_decision_function"])
        tampered = copy.deepcopy(acked)
        tampered["test_evaluation_plan"]["headline"] = []
        self.assertNotEqual(manifest.differences_outside_acknowledgement(frozen, tampered), [])

    def test_frozen_rules(self):
        def case(edit):
            m = self._frozen()
            edit(m)
            return m

        d = "validation_stage_decisions"
        cases = [
            case(lambda m: m[d]["calibration"]["logistic_regression"].update(A=-1.0)),
            case(lambda m: m[d].update(champion="random_forest")),
            case(lambda m: m[d]["calibration"]["hist_gradient_boosting"].update(status=None)),
            case(lambda m: m[d]["calibration"]["hist_gradient_boosting"].update(A=1.0)),
            case(lambda m: m["dataset"].update(observed_sha256="f" * 64)),
            case(lambda m: m[d]["development_results_files"][0].update(path="/abs/r.json")),
            case(lambda m: m[d]["development_results_files"][0].update(sha256="xyz")),
            case(lambda m: m[d]["development_results_files"].pop()),
            case(lambda m: m["pre_registered_configuration"]["seeds"].update(e2_split_seed=7)),
            case(lambda m: m.update(results={})),
            case(lambda m: m["provenance"].update(git_dirty=True)),
            case(lambda m: m["provenance"].update(git_commit="abc")),
            case(lambda m: m[d].update(champion_config_id="LR-01")),
            case(lambda m: m[d].update(challenger_config_id="HGB-01")),
            case(lambda m: m[d]["reliability_k_derived_edges"]["validation"]["logistic_regression"].pop()),
            case(lambda m: m[d]["reliability_k_derived_edges"]["validation"]["logistic_regression"][1].update(
                score_at_k=99.0)),
            case(lambda m: m[d]["reliability_k_derived_edges"].update(test="computed with labels")),
            case(lambda m: m[d]["empirical_thresholds_per_cost_ratio"]["logistic_regression"][0].update(
                threshold_decision_function=None)),
            case(lambda m: m[d]["empirical_thresholds_per_cost_ratio"]["hist_gradient_boosting"].pop()),
            case(lambda m: m[d]["bayes_thresholds_per_cost_ratio"]["logistic_regression"][0].update(
                probability_threshold=0.3)),
            case(lambda m: m[d]["bayes_thresholds_per_cost_ratio"].update(hist_gradient_boosting=[])),
            case(lambda m: m["test_evaluation_plan"]["headline"].pop()),
            case(lambda m: m["test_evaluation_plan"]["failed_run_rule"].update(completed="may rerun")),
            case(lambda m: m["conventions"].update(ranking="predict_proba")),
            case(lambda m: m["test_scope_acknowledgement"].update(statement="all hours")),
            case(lambda m: m.update(schema_version=1)),
        ]
        for i, m in enumerate(cases):
            with self.subTest(case=i):
                self.assertNotEqual(manifest.validate_freeze_manifest(m), [])

    def test_review_none_threshold_is_valid(self):
        m = self._frozen()
        m["validation_stage_decisions"]["empirical_thresholds_per_cost_ratio"]["logistic_regression"][0].update(
            threshold_decision_function=None, review_none=True)
        self.assertEqual(manifest.validate_freeze_manifest(m), [])

    def test_plan_records_d11_headline_and_d12_rule(self):
        plan = self.template["test_evaluation_plan"]
        self.assertEqual([h["id"] for h in plan["headline"]], ["H1", "H2", "H3"])
        self.assertIn("CBB", plan["headline"][0]["uncertainty"])
        self.assertIn("15-min", plan["headline"][0]["uncertainty"])
        self.assertIn("K = 50 and K = 100", plan["headline"][1]["quantity"])
        self.assertIn("10, 15 and 30", plan["headline"][2]["uncertainty"])
        self.assertIn("cannot change the champion", plan["headline"][2]["label"])
        self.assertEqual(plan["headline"][2]["wording"], plan["decisions"]["D7"])
        self.assertEqual(sorted(plan["decisions"], key=lambda k: int(k[1:])), [f"D{i}" for i in range(1, 13)])
        self.assertEqual(plan["failed_run_rule"]["lock_markers"][:4],
                         ["started", "label_free_done", "labels_joined", "completed"])


if __name__ == "__main__":
    unittest.main()
