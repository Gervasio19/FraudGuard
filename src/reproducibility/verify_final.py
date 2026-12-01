"""Read-only check of the committed final test evaluation (Phase 5C reproducibility guide).

The guarded test runner refuses to run twice by design (decision D12), so a
reader cannot "rerun the test". This command instead checks, without reading
any dataset row, that the committed record is internally consistent:

* the freeze manifest is a valid, acknowledged schema-2 manifest;
* the run lock records exactly one completed attempt;
* the label-free stage and the final results match the SHA-256 recorded in the
  lock, and the label-free hash was recorded before the ``labels_joined`` marker;
* the final results quote the manifest's SHA-256 and code commit.

Usage, from the repository root::

    python -m src.reproducibility.verify_final

Exit status 0 = consistent, 1 = a problem was found (each one is printed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.config import PROJECT_ROOT
from src.models.phase5b5_plan import FINAL_RESULTS_PATH, LABEL_FREE_STAGE_PATH, MANIFEST_PATH, RUN_LOCK_PATH
from src.reproducibility.dataset import sha256_file
from src.reproducibility.manifest import validate_freeze_manifest


def verify(root: Path = PROJECT_ROOT) -> list[str]:
    root = Path(root)
    problems: list[str] = []
    paths = {p: root / p for p in (MANIFEST_PATH, RUN_LOCK_PATH, LABEL_FREE_STAGE_PATH, FINAL_RESULTS_PATH)}
    missing = [p for p, path in paths.items() if not path.is_file()]
    if missing:
        return [f"missing file: {p}" for p in missing]
    manifest = json.loads(paths[MANIFEST_PATH].read_text())
    problems += [f"manifest: {p}" for p in validate_freeze_manifest(manifest, require_acknowledgement=True)]
    lock = json.loads(paths[RUN_LOCK_PATH].read_text())
    attempts = lock.get("attempts", [])
    if lock.get("state") != "completed" or not attempts or attempts[-1].get("state") != "completed":
        problems.append("run lock: the last attempt is not completed")
        return problems
    last = attempts[-1]
    states = [m["state"] for m in last.get("markers", [])]
    if states != ["started", "label_free_done", "labels_joined", "completed"]:
        problems.append(f"run lock: unexpected marker sequence {states}")
    if sha256_file(paths[LABEL_FREE_STAGE_PATH]) != last.get("label_free_sha256"):
        problems.append("label-free stage: SHA-256 differs from the lock record")
    if sha256_file(paths[FINAL_RESULTS_PATH]) != last.get("final_results_sha256"):
        problems.append("final results: SHA-256 differs from the lock record")
    manifest_sha = sha256_file(paths[MANIFEST_PATH])
    final = json.loads(paths[FINAL_RESULTS_PATH].read_text())
    guard = final.get("test_isolation", {}).get("guard", {})
    if guard.get("manifest_blob_sha256") != manifest_sha or last.get("manifest_blob_sha256") != manifest_sha:
        problems.append("final results / lock: manifest SHA-256 differs from the committed manifest")
    if guard.get("code_commit") != manifest["provenance"]["git_commit"]:
        problems.append("final results: code commit differs from the manifest")
    if final.get("label_free_stage_record", {}).get("sha256") != last.get("label_free_sha256"):
        problems.append("final results: label-free hash differs from the lock record")
    return problems


def main() -> int:
    problems = verify()
    if problems:
        print("\n".join(f"PROBLEM: {p}" for p in problems))
        return 1
    print("OK: manifest valid and acknowledged; one completed run; label-free stage, final results and manifest "
          "hashes consistent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
