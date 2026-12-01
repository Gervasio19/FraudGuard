"""Guards of the Phase 5B-5 final test run (protocol Sections 4.2 steps 9-11 and 12.1).

Three mechanisms, all independent of any data:

* :func:`check_preconditions` refuses to start unless the committed freeze
  manifest is frozen, valid, acknowledged (step 10) and changed since its
  freeze commit only in the acknowledgment fields (decision D2); the working
  tree is clean; the guarded code is unchanged since the manifest's code
  commit; the pinned development files match their SHA-256; and the run lock
  permits this attempt (decision D12). It reads no dataset row.
* :class:`RunLock` is the two-phase run-once lock of decision D12. It records
  each attempt and the markers ``started`` -> ``label_free_done`` ->
  ``labels_joined`` -> ``completed`` (or ``failed``).
* :class:`SealedLabels` holds the test labels from the moment the partition is
  split. Any access raises :class:`LabelAccessError` until :meth:`reveal` is
  called with the label-free stage file whose SHA-256 the lock recorded, after
  the ``labels_joined`` marker is written.

The rerun rules (D12):

* no lock: first attempt; guarded code must equal the manifest's code commit;
* last attempt failed before the labels were joined: a rerun after a fix is
  allowed with a logged reason;
* last attempt failed after the labels were joined: a rerun is allowed only as
  a logged technical fix (``technical_fix=True`` and a reason); the earlier
  partial output is kept;
* completed (or a final result file exists): never rerun.

A rerun may run committed code that differs from the manifest's code commit
(that is the fix); the changed files are recorded in the lock. The manifest
itself can still change only in its acknowledgment fields, so no frozen
decision, threshold, metric list or headline can change.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from src.models.phase5b5_plan import (
    FAILED_ATTEMPTS_DIR, FINAL_RESULTS_PATH, GUARDED_CODE_PATHS, LABEL_FREE_STAGE_PATH, MANIFEST_PATH,
    RUN_LOCK_PATH, RUNNER_OUTPUT_PATHS,
)
from src.reproducibility.dataset import sha256_file
from src.reproducibility.manifest import (
    acknowledgement_state, differences_outside_acknowledgement, dumps_strict, utc_now, validate_freeze_manifest,
)

STARTED, LABEL_FREE_DONE, LABELS_JOINED, COMPLETED, FAILED = (
    "started", "label_free_done", "labels_joined", "completed", "failed")


class Refusal(RuntimeError):
    """A precondition of the guarded test run is not met; nothing was read or run."""

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


class LabelAccessError(RuntimeError):
    """The sealed test labels were accessed before the label-free stage was hashed and joined."""


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------

def git(root: Path, *args: str, check: bool = True) -> str | None:
    try:
        completed = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        raise Refusal("git_unavailable", f"git could not run: {error}") from error
    if completed.returncode != 0:
        if check:
            raise Refusal("git_error", f"git {' '.join(args)} failed: {completed.stderr.strip()}")
        return None
    return completed.stdout.strip()


def git_bytes(root: Path, *args: str) -> bytes | None:
    completed = subprocess.run(["git", "-C", str(root), *args], capture_output=True, timeout=60)
    return completed.stdout if completed.returncode == 0 else None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_runner_output(path: str) -> bool:
    return any(path == p or path.startswith(p.rstrip("/") + "/") for p in RUNNER_OUTPUT_PATHS)


def dirty_paths(root: Path) -> list[str]:
    """Paths with uncommitted changes (tracked or untracked), excluding the runner's own outputs."""
    status = git(root, "status", "--porcelain", "--untracked-files=all")
    paths = []
    for line in status.splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        if not _is_runner_output(path):
            paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# Run lock (decision D12)
# ---------------------------------------------------------------------------

class RunLock:
    """Two-phase run-once lock stored as strict JSON at ``reports/phase5b5_run_lock.json``."""

    def __init__(self, root: Path, relative_path: str = RUN_LOCK_PATH):
        self.root = Path(root)
        self.path = self.root / relative_path

    def read(self) -> dict | None:
        return json.loads(self.path.read_text()) if self.path.is_file() else None

    def _write(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(dumps_strict(record))

    def begin(self, attempt: dict) -> dict:
        record = self.read() or {"lock_type": "fraudguard_phase5b5_run_lock",
                                 "rule": "decision D12 (owner + mentor, 2026-12-01)", "attempts": []}
        attempt = {"attempt": len(record["attempts"]) + 1, "state": STARTED, "started_at_utc": utc_now(),
                   "markers": [{"state": STARTED, "at_utc": utc_now()}], **attempt}
        record["attempts"].append(attempt)
        record["state"] = STARTED
        self._write(record)
        return attempt

    def mark(self, state: str, **info) -> None:
        record = self.read()
        if record is None or not record["attempts"]:
            raise RuntimeError("No attempt has begun.")
        current = record["attempts"][-1]
        order = (STARTED, LABEL_FREE_DONE, LABELS_JOINED, COMPLETED)
        if state != FAILED and order.index(state) != order.index(current["state"]) + 1:
            raise RuntimeError(f"Lock marker {state!r} cannot follow {current['state']!r}.")
        if state == FAILED:
            current["failed_after"] = current["state"]
        current["state"] = state
        current["markers"].append({"state": state, "at_utc": utc_now()})
        current.update(info)
        record["state"] = state
        self._write(record)

    def last_attempt(self) -> dict | None:
        record = self.read()
        return record["attempts"][-1] if record and record["attempts"] else None


def labels_were_joined(attempt: dict) -> bool:
    """True if the attempt reached (or failed after) the ``labels_joined`` marker."""
    reached = attempt.get("failed_after", attempt["state"])
    return reached in (LABELS_JOINED, COMPLETED)


def rerun_permission(lock: RunLock, root: Path, rerun_reason: str | None, technical_fix: bool) -> dict:
    """Apply decision D12 to the lock state. Returns the attempt kind, or raises :class:`Refusal`."""
    if (Path(root) / FINAL_RESULTS_PATH).exists():
        raise Refusal("result_exists", f"{FINAL_RESULTS_PATH} exists: the test run has already produced results.")
    last = lock.last_attempt()
    if last is None:
        if rerun_reason or technical_fix:
            raise Refusal("no_earlier_attempt", "A rerun reason was given but no earlier attempt exists.")
        return {"kind": "first_attempt"}
    if last["state"] == COMPLETED:
        raise Refusal("already_completed", "The run lock records a completed run; it is never rerun (D12).")
    if last["state"] != FAILED:
        raise Refusal("attempt_not_closed",
                      f"The last attempt is still in state {last['state']!r} (interrupted). Record it as failed "
                      "with mark_interrupted_attempt_failed() and give a rerun reason.")
    if not rerun_reason or not rerun_reason.strip():
        raise Refusal("rerun_reason_missing", "A rerun after a failed attempt needs a logged reason (D12).")
    if labels_were_joined(last):
        if not technical_fix:
            raise Refusal("labels_already_joined",
                          "The failed attempt had joined the test labels. A rerun is allowed only to fix a "
                          "technical error, logged as a deviation (pass technical_fix=True) (D12).")
        return {"kind": "rerun_after_labels_joined_technical_fix", "reason": rerun_reason,
                "deviation": True, "previous_attempt": last["attempt"]}
    if technical_fix:
        raise Refusal("technical_fix_not_applicable",
                      "The failed attempt never joined the labels; rerun without technical_fix (D12).")
    return {"kind": "rerun_before_labels_joined", "reason": rerun_reason, "deviation": False,
            "previous_attempt": last["attempt"]}


def mark_interrupted_attempt_failed(root: Path, note: str) -> None:
    """Close an attempt that stopped without a 'failed' marker (e.g. the process was killed)."""
    lock = RunLock(root)
    last = lock.last_attempt()
    if last is None or last["state"] in (COMPLETED, FAILED):
        raise RuntimeError("There is no open attempt to close.")
    lock.mark(FAILED, error=f"interrupted: {note}")


def preserve_partial_outputs(root: Path, attempt_number: int) -> list[str]:
    """Move a failed attempt's partial outputs into the failed-attempts folder (kept, never deleted)."""
    root = Path(root)
    target = root / FAILED_ATTEMPTS_DIR / f"attempt_{attempt_number}"
    moved = []
    for relative in (LABEL_FREE_STAGE_PATH,):
        source = root / relative
        if source.exists():
            target.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target / source.name))
            moved.append((target / source.name).relative_to(root).as_posix())
    return moved


# ---------------------------------------------------------------------------
# Preconditions
# ---------------------------------------------------------------------------

def freeze_commit(root: Path, manifest_path: str) -> str:
    """The commit that first added the manifest (the step-9 freeze commit)."""
    commits = git(root, "log", "--diff-filter=A", "--format=%H", "--", manifest_path)
    if not commits:
        raise Refusal("manifest_not_committed", f"{manifest_path} has never been committed.")
    return commits.splitlines()[-1]


def check_preconditions(root: Path, manifest_path: str = MANIFEST_PATH, rerun_reason: str | None = None,
                        technical_fix: bool = False) -> dict:
    """Every check that must pass before the guarded run reads any data. Raises :class:`Refusal`."""
    root = Path(root)
    path = root / manifest_path
    if not path.is_file():
        raise Refusal("manifest_missing", f"{manifest_path} does not exist.")
    if git(root, "ls-files", "--error-unmatch", "--", manifest_path, check=False) is None:
        raise Refusal("manifest_untracked", f"{manifest_path} is not tracked in git.")
    working_bytes = path.read_bytes()
    head_bytes = git_bytes(root, "show", f"HEAD:{manifest_path}")
    if head_bytes is None or head_bytes != working_bytes:
        raise Refusal("manifest_uncommitted", f"{manifest_path} differs from its committed version at HEAD.")
    try:
        manifest = json.loads(working_bytes)
    except json.JSONDecodeError as error:
        raise Refusal("manifest_invalid", f"{manifest_path} is not valid JSON: {error}") from error
    if manifest.get("status") != "frozen":
        raise Refusal("manifest_not_frozen", f"status is {manifest.get('status')!r}, not 'frozen'.")
    problems = validate_freeze_manifest(manifest)
    if problems:
        raise Refusal("manifest_invalid", "; ".join(problems))
    if acknowledgement_state(manifest) != "complete":
        raise Refusal("acknowledgement_missing", "The test-scope acknowledgment and approval (step 10) are missing.")

    frozen_at = freeze_commit(root, manifest_path)
    frozen_bytes = git_bytes(root, "show", f"{frozen_at}:{manifest_path}")
    frozen = json.loads(frozen_bytes)
    outside = differences_outside_acknowledgement(frozen, manifest)
    if outside:
        raise Refusal("manifest_changed_after_freeze",
                      "The manifest changed after its freeze commit outside the acknowledgment fields (D2): "
                      + ", ".join(outside[:10]))
    if validate_freeze_manifest(frozen) != []:
        raise Refusal("manifest_invalid", "The freeze-commit version of the manifest is not a valid frozen manifest.")
    if frozen.get("provenance", {}).get("approved_by") is not None:
        raise Refusal("manifest_invalid", "The freeze commit already carried an acknowledgment (D2: separate commit).")

    dirty = dirty_paths(root)
    if dirty:
        raise Refusal("working_tree_dirty", "Uncommitted changes: " + ", ".join(dirty[:10]))

    lock = RunLock(root)
    permission = rerun_permission(lock, root, rerun_reason, technical_fix)

    code_commit = manifest["provenance"]["git_commit"]
    if git(root, "cat-file", "-e", f"{code_commit}^{{commit}}", check=False) is None:
        raise Refusal("code_commit_unknown", f"The manifest's code commit {code_commit} is not in this repository.")
    if git(root, "merge-base", "--is-ancestor", code_commit, "HEAD", check=False) is None:
        raise Refusal("code_commit_not_ancestor", f"{code_commit} is not an ancestor of HEAD.")
    changed = git(root, "diff", "--name-only", code_commit, "HEAD", "--", *GUARDED_CODE_PATHS)
    changed_files = [line for line in changed.splitlines() if line]
    if changed_files and permission["kind"] == "first_attempt":
        raise Refusal("code_changed_since_manifest",
                      "Guarded code changed since the manifest's code commit: " + ", ".join(changed_files[:10]))

    pinned = []
    for entry in manifest["validation_stage_decisions"]["development_results_files"]:
        file_path = root / entry["path"]
        observed = sha256_file(file_path) if file_path.is_file() else None
        if observed != entry["sha256"]:
            raise Refusal("development_file_mismatch", f"{entry['path']}: SHA-256 {observed} != {entry['sha256']}.")
        pinned.append({"path": entry["path"], "sha256": observed})

    head = git(root, "rev-parse", "HEAD")
    ack_commit = git(root, "log", "-1", "--format=%H", "--", manifest_path)
    ack_commit_time = int(git(root, "log", "-1", "--format=%ct", "--", manifest_path))
    return {
        "manifest": manifest,
        "record": {
            "manifest_path": manifest_path,
            "manifest_blob_sha256": sha256_bytes(working_bytes),
            "manifest_git_blob": git(root, "rev-parse", f"HEAD:{manifest_path}"),
            "freeze_commit": frozen_at,
            "acknowledgement_commit": ack_commit,
            "acknowledgement_commit_unix_time": ack_commit_time,
            "code_commit": code_commit,
            "head_commit": head,
            "guarded_code_changed_since_code_commit": changed_files,
            "pinned_development_files_verified": pinned,
            "attempt": permission,
            "checks_passed": [
                "manifest exists, is tracked and equals HEAD", "status frozen; schema-2 validation incl. "
                "acknowledgment", "diff since freeze commit limited to acknowledgment fields (D2)",
                "clean working tree (runner outputs excluded)", "run lock permits this attempt (D12)",
                "guarded code unchanged since the code commit" if not changed_files else
                "guarded code changed since the code commit: logged rerun (D12)",
                "pinned development files match SHA-256"],
        },
    }


# ---------------------------------------------------------------------------
# Sealed test labels (decision D3)
# ---------------------------------------------------------------------------

class SealedLabels:
    """Test labels that cannot be read until the label-free stage is hashed and the join is recorded.

    ``len()`` is allowed (the row count is label-free). Every other access,
    including NumPy conversion, iteration and indexing, raises
    :class:`LabelAccessError` until :meth:`reveal` succeeds.
    """

    __slots__ = ("_values", "_n", "_revealed")

    def __init__(self, values):
        object.__setattr__(self, "_values", np.asarray(values).copy())
        object.__setattr__(self, "_n", int(len(self._values)))
        object.__setattr__(self, "_revealed", False)

    def __len__(self) -> int:
        return self._n

    def _refuse(self, *args, **kwargs):
        raise LabelAccessError("Test labels are sealed until the label-free stage is hashed and joined.")

    __array__ = __iter__ = __getitem__ = __contains__ = _refuse
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _refuse
    __hash__ = None

    def __getattr__(self, name):
        raise LabelAccessError(f"Test labels are sealed (attribute {name!r}).")

    def __setattr__(self, name, value):
        raise LabelAccessError("Sealed labels are read-only.")

    @property
    def revealed(self) -> bool:
        return object.__getattribute__(self, "_revealed")

    def reveal(self, label_free_path: Path, expected_sha256: str, lock: RunLock) -> np.ndarray:
        """Return the labels after checking the label-free file hash and the ``labels_joined`` marker."""
        attempt = lock.last_attempt()
        if attempt is None or attempt["state"] != LABELS_JOINED:
            raise LabelAccessError("The run lock has no 'labels_joined' marker for the current attempt.")
        if attempt.get("label_free_sha256") != expected_sha256:
            raise LabelAccessError("The lock's label-free hash differs from the expected hash.")
        path = Path(label_free_path)
        if not path.is_file() or sha256_file(path) != expected_sha256:
            raise LabelAccessError("The label-free stage file is missing or its SHA-256 changed.")
        object.__setattr__(self, "_revealed", True)
        return object.__getattribute__(self, "_values").copy()
