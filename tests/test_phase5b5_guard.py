"""Tests for the Phase 5B-5 guards: refusal matrix, two-phase run lock (D12) and sealed labels (D3).

Every test works in a temporary Git repository with synthetic files. No
dataset row is read and nothing is fitted.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.models import phase5b5_guard as gd
from src.models.phase5b5_plan import (
    FAILED_ATTEMPTS_DIR, FINAL_RESULTS_PATH, LABEL_FREE_STAGE_PATH, MANIFEST_PATH, PINNED_DEVELOPMENT_FILES,
)
from src.reproducibility.dataset import sha256_file
from src.reproducibility.manifest import dumps_strict
from tests.test_reproducibility import synthetic_frozen_manifest


def run_git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


class Repo:
    """A temporary repository laid out like the project: code commit, freeze commit, acknowledgment commit."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        run_git(self.root, "init", "-q", "-b", "main")
        run_git(self.root, "config", "user.email", "synthetic@example.invalid")
        run_git(self.root, "config", "user.name", "synthetic")
        run_git(self.root, "config", "commit.gpgsign", "false")
        self.write("src/runner.py", "print('synthetic runner')\n")
        self.write("tests/test_x.py", "# synthetic\n")
        self.write("requirements.txt", "numpy==2.3.2\n")
        for relative, _ in PINNED_DEVELOPMENT_FILES:
            self.write(relative, json.dumps({"synthetic": relative}) + "\n")
        self.code_commit = self.commit("code")

    def write(self, relative: str, text: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def commit(self, message: str) -> str:
        run_git(self.root, "add", "-A")
        run_git(self.root, "commit", "-q", "-m", message)
        return run_git(self.root, "rev-parse", "HEAD")

    def manifest(self, acknowledged: bool) -> dict:
        m = synthetic_frozen_manifest(acknowledged)
        m["provenance"]["git_commit"] = self.code_commit
        for entry in m["validation_stage_decisions"]["development_results_files"]:
            entry["sha256"] = sha256_file(self.root / entry["path"])
        return m

    def freeze(self, acknowledged_in_freeze: bool = False) -> None:
        self.write(MANIFEST_PATH, dumps_strict(self.manifest(acknowledged_in_freeze)))
        self.freeze_commit = self.commit("freeze manifest")

    def acknowledge(self, edit=None) -> None:
        m = self.manifest(True)
        if edit:
            edit(m)
        self.write(MANIFEST_PATH, dumps_strict(m))
        self.ack_commit = self.commit("acknowledge")

    def ready(self) -> "Repo":
        self.freeze()
        self.acknowledge()
        return self

    def cleanup(self):
        self.tmp.cleanup()


class TestRefusalMatrix(unittest.TestCase):
    def setUp(self):
        self.repo = Repo()

    def tearDown(self):
        self.repo.cleanup()

    def refused(self, code: str, **kwargs):
        with self.assertRaises(gd.Refusal) as ctx:
            gd.check_preconditions(self.repo.root, **kwargs)
        self.assertEqual(ctx.exception.code, code, str(ctx.exception))

    def test_ready_repository_passes(self):
        self.repo.ready()
        record = gd.check_preconditions(self.repo.root)["record"]
        self.assertEqual(record["code_commit"], self.repo.code_commit)
        self.assertEqual(record["freeze_commit"], self.repo.freeze_commit)
        self.assertEqual(record["acknowledgement_commit"], self.repo.ack_commit)
        self.assertEqual(record["attempt"], {"kind": "first_attempt"})
        self.assertEqual(record["guarded_code_changed_since_code_commit"], [])
        self.assertEqual(record["manifest_blob_sha256"], sha256_file(self.repo.root / MANIFEST_PATH))
        self.assertEqual(len(record["pinned_development_files_verified"]), len(PINNED_DEVELOPMENT_FILES))

    def test_missing_manifest(self):
        self.refused("manifest_missing")

    def test_uncommitted_new_manifest(self):
        self.repo.write(MANIFEST_PATH, dumps_strict(self.repo.manifest(True)))
        self.refused("manifest_untracked")

    def test_modified_manifest(self):
        self.repo.ready()
        self.repo.write(MANIFEST_PATH, (self.repo.root / MANIFEST_PATH).read_text() + " ")
        self.refused("manifest_uncommitted")

    def test_template_status(self):
        m = self.repo.manifest(True)
        m["status"] = "template"
        self.repo.write(MANIFEST_PATH, dumps_strict(m))
        self.repo.commit("template")
        self.refused("manifest_not_frozen")

    def test_missing_acknowledgement(self):
        self.repo.freeze()
        self.refused("acknowledgement_missing")

    def test_acknowledgement_in_the_freeze_commit(self):
        self.repo.freeze(acknowledged_in_freeze=True)
        self.refused("manifest_invalid")

    def test_acknowledgement_commit_that_changes_a_threshold(self):
        self.repo.freeze()
        self.repo.acknowledge(lambda m: m["validation_stage_decisions"]["empirical_thresholds_per_cost_ratio"][
            "logistic_regression"][0].update(threshold_decision_function=0.5))
        self.refused("manifest_changed_after_freeze")

    def test_tampered_scope_statement_is_invalid_not_unacknowledged(self):
        self.repo.freeze()
        self.repo.acknowledge(lambda m: m["test_scope_acknowledgement"].update(statement="all hours"))
        self.refused("manifest_invalid")

    def test_acknowledgement_commit_that_changes_the_headline(self):
        self.repo.freeze()
        # a plan edit also fails schema validation (plan differs from code), so either refusal is acceptable
        self.repo.acknowledge(lambda m: m["test_evaluation_plan"]["headline"].pop())
        with self.assertRaises(gd.Refusal) as ctx:
            gd.check_preconditions(self.repo.root)
        self.assertIn(ctx.exception.code, ("manifest_invalid", "manifest_changed_after_freeze"))

    def test_dirty_working_tree(self):
        self.repo.ready()
        self.repo.write("src/scratch.py", "x = 1\n")
        self.refused("working_tree_dirty")

    def test_runner_outputs_do_not_count_as_dirty(self):
        self.repo.ready()
        self.repo.write(f"{FAILED_ATTEMPTS_DIR}/attempt_1/x.json", "{}")
        self.assertEqual(gd.dirty_paths(self.repo.root), [])

    def test_code_changed_since_the_manifest(self):
        self.repo.ready()
        self.repo.write("src/runner.py", "print('changed')\n")
        self.repo.commit("change runner")
        self.refused("code_changed_since_manifest")

    def test_docs_may_change_since_the_manifest(self):
        self.repo.ready()
        self.repo.write("docs/WORK_LOG.md", "note\n")
        self.repo.commit("docs")
        gd.check_preconditions(self.repo.root)

    def test_result_file_already_exists(self):
        self.repo.ready()
        self.repo.write(FINAL_RESULTS_PATH, "{}")
        self.refused("result_exists")

    def test_pinned_development_file_changed(self):
        self.repo.ready()
        self.repo.write(PINNED_DEVELOPMENT_FILES[1][0], "{\"changed\": true}\n")
        self.repo.commit("edit a development file")
        self.refused("development_file_mismatch")

    def test_rerun_reason_without_an_earlier_attempt(self):
        self.repo.ready()
        self.refused("no_earlier_attempt", rerun_reason="why")


class TestRunLockD12(unittest.TestCase):
    def setUp(self):
        self.repo = Repo().ready()
        self.lock = gd.RunLock(self.repo.root)

    def tearDown(self):
        self.repo.cleanup()

    def refused(self, code: str, **kwargs):
        with self.assertRaises(gd.Refusal) as ctx:
            gd.check_preconditions(self.repo.root, **kwargs)
        self.assertEqual(ctx.exception.code, code, str(ctx.exception))

    def test_markers_must_follow_the_two_phase_order(self):
        self.lock.begin({"kind": "first_attempt"})
        with self.assertRaises(RuntimeError):
            self.lock.mark(gd.LABELS_JOINED)
        self.lock.mark(gd.LABEL_FREE_DONE, label_free_sha256="a" * 64)
        self.lock.mark(gd.LABELS_JOINED)
        with self.assertRaises(RuntimeError):
            self.lock.mark(gd.LABEL_FREE_DONE)
        self.lock.mark(gd.COMPLETED)
        self.assertEqual([m["state"] for m in self.lock.last_attempt()["markers"]],
                         ["started", "label_free_done", "labels_joined", "completed"])

    def test_completed_run_is_never_rerun(self):
        self.lock.begin({"kind": "first_attempt"})
        for state in (gd.LABEL_FREE_DONE, gd.LABELS_JOINED, gd.COMPLETED):
            self.lock.mark(state)
        self.refused("already_completed", rerun_reason="again", technical_fix=True)

    def test_failure_before_the_join_allows_a_logged_rerun(self):
        self.lock.begin({"kind": "first_attempt"})
        self.lock.mark(gd.LABEL_FREE_DONE, label_free_sha256="a" * 64)
        self.lock.mark(gd.FAILED, error="synthetic")
        self.assertFalse(gd.labels_were_joined(self.lock.last_attempt()))
        self.refused("rerun_reason_missing")
        self.refused("technical_fix_not_applicable", rerun_reason="fixed", technical_fix=True)
        record = gd.check_preconditions(self.repo.root, rerun_reason="fixed a typo")["record"]
        self.assertEqual(record["attempt"]["kind"], "rerun_before_labels_joined")
        self.assertFalse(record["attempt"]["deviation"])

    def test_failure_after_the_join_allows_only_a_technical_fix(self):
        self.lock.begin({"kind": "first_attempt"})
        self.lock.mark(gd.LABEL_FREE_DONE)
        self.lock.mark(gd.LABELS_JOINED)
        self.lock.mark(gd.FAILED, error="synthetic")
        self.assertTrue(gd.labels_were_joined(self.lock.last_attempt()))
        self.refused("labels_already_joined", rerun_reason="retry")
        record = gd.check_preconditions(self.repo.root, rerun_reason="fix crash", technical_fix=True)["record"]
        self.assertEqual(record["attempt"]["kind"], "rerun_after_labels_joined_technical_fix")
        self.assertTrue(record["attempt"]["deviation"])

    def test_interrupted_attempt_must_be_closed_first(self):
        self.lock.begin({"kind": "first_attempt"})
        self.lock.mark(gd.LABEL_FREE_DONE)
        self.lock.mark(gd.LABELS_JOINED)
        self.refused("attempt_not_closed", rerun_reason="crash", technical_fix=True)
        gd.mark_interrupted_attempt_failed(self.repo.root, "process killed")
        self.assertEqual(self.lock.last_attempt()["failed_after"], gd.LABELS_JOINED)
        gd.check_preconditions(self.repo.root, rerun_reason="crash", technical_fix=True)

    def test_rerun_may_run_fixed_code_and_records_the_change(self):
        self.lock.begin({"kind": "first_attempt"})
        self.lock.mark(gd.FAILED, error="synthetic")
        self.repo.write("src/runner.py", "print('fixed')\n")
        self.repo.commit("fix runner")
        record = gd.check_preconditions(self.repo.root, rerun_reason="fixed runner bug")["record"]
        self.assertEqual(record["guarded_code_changed_since_code_commit"], ["src/runner.py"])

    def test_partial_output_is_kept(self):
        self.lock.begin({"kind": "first_attempt"})
        self.repo.write(LABEL_FREE_STAGE_PATH, "{\"stage\": 1}\n")
        self.lock.mark(gd.FAILED, error="synthetic")
        moved = gd.preserve_partial_outputs(self.repo.root, 1)
        self.assertEqual(moved, [f"{FAILED_ATTEMPTS_DIR}/attempt_1/{Path(LABEL_FREE_STAGE_PATH).name}"])
        self.assertTrue((self.repo.root / moved[0]).is_file())
        self.assertFalse((self.repo.root / LABEL_FREE_STAGE_PATH).exists())


class TestSealedLabels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.labels = gd.SealedLabels(np.array([True, False, False, True]))
        self.lock = gd.RunLock(self.root)
        self.path = self.root / LABEL_FREE_STAGE_PATH
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{\"stage\": \"label-free\"}\n")
        self.sha = sha256_file(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_access_raises_while_sealed(self):
        self.assertEqual(len(self.labels), 4)
        attempts = (lambda: np.asarray(self.labels), lambda: list(self.labels), lambda: self.labels[0],
                    lambda: self.labels.sum(), lambda: self.labels == 1, lambda: np.sum(self.labels),
                    lambda: 1 in self.labels, lambda: self.labels.astype(bool))
        for attempt in attempts:
            with self.assertRaises(gd.LabelAccessError):
                attempt()
        self.assertFalse(self.labels.revealed)

    def test_reveal_requires_the_labels_joined_marker(self):
        self.lock.begin({"kind": "first_attempt"})
        self.lock.mark(gd.LABEL_FREE_DONE, label_free_sha256=self.sha)
        with self.assertRaises(gd.LabelAccessError):
            self.labels.reveal(self.path, self.sha, self.lock)
        self.lock.mark(gd.LABELS_JOINED)
        y = self.labels.reveal(self.path, self.sha, self.lock)
        np.testing.assert_array_equal(y, [True, False, False, True])
        self.assertTrue(self.labels.revealed)

    def test_reveal_refuses_a_changed_label_free_file(self):
        self.lock.begin({"kind": "first_attempt"})
        self.lock.mark(gd.LABEL_FREE_DONE, label_free_sha256=self.sha)
        self.lock.mark(gd.LABELS_JOINED)
        self.path.write_text("{\"stage\": \"edited after hashing\"}\n")
        with self.assertRaises(gd.LabelAccessError):
            self.labels.reveal(self.path, self.sha, self.lock)

    def test_reveal_refuses_a_hash_other_than_the_locked_one(self):
        self.lock.begin({"kind": "first_attempt"})
        self.lock.mark(gd.LABEL_FREE_DONE, label_free_sha256="b" * 64)
        self.lock.mark(gd.LABELS_JOINED)
        with self.assertRaises(gd.LabelAccessError):
            self.labels.reveal(self.path, self.sha, self.lock)


if __name__ == "__main__":
    unittest.main()
