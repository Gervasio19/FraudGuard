"""Freeze-manifest builder (protocol Section 4.2, step 9; Phase 5B-5, decisions D1 and D2).

Builds ``reports/phase5_freeze_manifest.json`` (schema 2) from the recorded
development result files and the current Git commit. It fits nothing, scores
nothing and parses no dataset row: the dataset is checked by its SHA-256 over
the file bytes only, as in every earlier phase.

Each frozen value is copied from a pinned development file and cross-checked
against a second source where one exists:

* selected pair and champion: ``phase5b3_results.json`` (``selection_continuity``
  and ``champion_decision``), parameters from ``phase5b2_grid_results.json``;
* calibrators: ``phase5b3_results.json``, equal to ``phase5b4_results.json``
  (``calibrators.selected_pair_check``);
* validation K-derived edges: ``phase5b3_results.json``;
* empirical and Bayes thresholds per R: ``phase5b4_results.json``
  (``step5_per_r_thresholds``), Bayes recomputed as ``p* = 1/R``.

The acknowledgment and approval fields stay empty (decision D2): they are
filled by the separate step-10 commit.

Usage, from the repository root (clean working tree required)::

    python -m src.models.phase5b5_freeze [--output reports/phase5_freeze_manifest.json]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from src.config import PROJECT_ROOT
from src.evaluation.cost_thresholds import bayes_logit_threshold
from src.models.phase5_settings import pre_registered_configuration
from src.models.phase5b5_plan import MANIFEST_PATH, PINNED_DEVELOPMENT_FILES
from src.reproducibility.dataset import sha256_file, verify_dataset
from src.reproducibility.manifest import (
    MODEL_FAMILIES, NOT_AVAILABLE_UNCALIBRATED, REQUIREMENTS_FILE, TRANSITIVE_PACKAGES, freeze_manifest_template,
    git_state, installed_version, parse_requirements, utc_now, validate_freeze_manifest, write_result_json,
)

FAMILY_LABEL = {"logistic_regression": "LR", "hist_gradient_boosting": "HGB"}


class FreezeError(RuntimeError):
    """The development records are inconsistent; no manifest is written."""


def _load(root: Path, relative: str) -> dict:
    path = Path(root) / relative
    if not path.is_file():
        raise FreezeError(f"{relative} is missing.")
    return json.loads(path.read_text())


def frozen_decisions(grid: dict, phase5b3: dict, phase5b4: dict) -> dict:
    """The validation-stage decisions, copied from the development records and cross-checked."""
    operations = pre_registered_configuration()["operations"]
    r_grid = [float(r) for r in operations["review_cost_ratio_R"]]
    selected_ids = phase5b3["selection_continuity"]["selected"]
    if phase5b3["selection_continuity"]["recorded_phase5b2_grid"]["recorded_selected"] != selected_ids:
        raise FreezeError("5B-3 selection differs from the recorded 5B-2 grid selection.")
    decision = phase5b3["champion_decision"]
    selected = {}
    for family in MODEL_FAMILIES:
        cid = selected_ids[family]
        configuration = grid["configurations"][cid]
        if configuration["family"] != family:
            raise FreezeError(f"{cid} is not a {family} configuration.")
        selected[family] = {"config_id": cid, "params": configuration["params"],
                            "effective_params": configuration["fit"]["effective_params"]}
    if (selected[decision["champion"]]["config_id"], selected[decision["challenger"]]["config_id"]) != (
            decision["champion_config_id"], decision["challenger_config_id"]):
        raise FreezeError("The champion record does not match the selected pair.")
    if phase5b4["champion_record"]["champion_config_id"] != decision["champion_config_id"]:
        raise FreezeError("5B-4 quotes a different champion than 5B-3.")

    calibration, empirical, bayes, k_edges = {}, {}, {}, {}
    for family in MODEL_FAMILIES:
        label, cid = FAMILY_LABEL[family], selected[family]["config_id"]
        c = phase5b3["calibration"]["calibrators"][label]["sigmoid_c_a"]
        if c["calibrated"]:
            check = phase5b4["calibrators"]["selected_pair_check"][cid]
            if (check["A"], check["B"]) != (c["A"], c["B"]):
                raise FreezeError(f"{cid}: the 5B-4 calibrator differs from 5B-3.")
            calibration[family] = {"status": "calibrated", "A": c["A"], "B": c["B"]}
        else:
            calibration[family] = {"status": "uncalibrated", "A": None, "B": None}
        k_edges[family] = [{"k": int(e["k"]), "score_at_k": e["score_at_k"]}
                           for e in phase5b3["calibration"]["k_derived_edges"]["edges"][label]]

        rows = phase5b4["step5_per_r_thresholds"]["by_model"][cid]["review_cost"]
        if [r["R"] for r in rows] != r_grid:
            raise FreezeError(f"{cid}: the 5B-4 thresholds do not cover the frozen R grid.")
        empirical[family] = [{"R": r["R"],
                              "threshold_decision_function": r["empirical_cost_minimizing"][
                                  "threshold_decision_function"],
                              "review_none": r["empirical_cost_minimizing"]["review_none"]} for r in rows]
        if calibration[family]["status"] == "calibrated":
            bayes[family] = []
            for r in rows:
                entry = {"R": r["R"], "probability_threshold": 1.0 / r["R"],
                         "calibrated_logit_threshold": bayes_logit_threshold(r["R"])}
                recorded = r["bayes"]
                if (recorded["probability_threshold"], recorded["calibrated_logit_threshold"]) != (
                        entry["probability_threshold"], entry["calibrated_logit_threshold"]):
                    raise FreezeError(f"{cid}: R = {r['R']}: recomputed Bayes threshold differs from 5B-4.")
                bayes[family].append(entry)
        else:
            bayes[family] = {"status": NOT_AVAILABLE_UNCALIBRATED}
    return {
        "selected_configurations": selected,
        "calibration": calibration,
        "champion": decision["champion"],
        "champion_config_id": decision["champion_config_id"],
        "challenger_config_id": decision["challenger_config_id"],
        "reliability_k_derived_edges": {"validation": k_edges},
        "empirical_thresholds_per_cost_ratio": empirical,
        "bayes_thresholds_per_cost_ratio": bayes,
    }


def environment_record() -> dict:
    packages = {name: installed_version(name) for name in parse_requirements(REQUIREMENTS_FILE)}
    packages.update({name: installed_version(name) for name in TRANSITIVE_PACKAGES})
    return {"python": platform.python_version(), "packages": packages}


def build_freeze_manifest(root: Path = PROJECT_ROOT, allow_dirty: bool = False, dataset_path: Path | None = None,
                          now: str | None = None) -> dict:
    """Return the frozen schema-2 manifest. ``allow_dirty`` is for synthetic tests only."""
    root = Path(root)
    git = git_state(root)
    if git["commit"] is None:
        raise FreezeError("Git is unavailable; the code commit cannot be recorded.")
    if git["dirty"] and not allow_dirty:
        raise FreezeError("The working tree is dirty; the manifest must record a clean code commit.")
    files = {relative: _load(root, relative) for relative, _ in PINNED_DEVELOPMENT_FILES[:3]}
    grid, phase5b3, phase5b4 = (files[p] for p, _ in PINNED_DEVELOPMENT_FILES[:3])
    dataset = verify_dataset(dataset_path) if dataset_path is not None else verify_dataset()
    if dataset["status"] != "ok":
        raise FreezeError(f"Dataset check failed: {dataset['status']}.")
    stamp = now or utc_now()

    manifest = freeze_manifest_template()
    manifest["status"] = "frozen"
    manifest["notes"] = [
        "FROZEN at protocol Section 4.2 step 9 (Phase 5B-5). No test row has been scored or labelled.",
        "Decisions are copied from the pinned development files and cross-checked (src/models/phase5b5_freeze.py).",
        "This manifest never stores metric values or predictions; it holds decisions and points to result files "
        "pinned by SHA-256.",
        "Only the acknowledgment and approval fields may change after the freeze commit, in the separate step-10 "
        "commit (decision D2). The guarded runner refuses any other difference.",
        "provenance.git_commit is the code commit containing the guarded runner; the manifest is committed after "
        "it. Paths are repository-relative.",
    ]
    manifest["provenance"].update(git_commit=git["commit"], git_dirty=bool(git["dirty"]), created_at_utc=stamp,
                                  frozen_at_utc=stamp)
    manifest["environment"] = environment_record()
    manifest["dataset"]["observed_sha256"] = dataset["observed_sha256"]
    decisions = frozen_decisions(grid, phase5b3, phase5b4)
    decisions["reliability_k_derived_edges"]["test"] = \
        manifest["validation_stage_decisions"]["reliability_k_derived_edges"]["test"]
    decisions["development_results_files"] = [
        {"path": relative, "sha256": sha256_file(root / relative), "role": role}
        for relative, role in PINNED_DEVELOPMENT_FILES]
    manifest["validation_stage_decisions"] = decisions
    problems = validate_freeze_manifest(manifest)
    if problems and not (allow_dirty and problems == [
            "a frozen manifest must be built from a clean working tree (git_dirty false)"]):
        raise FreezeError("The built manifest is invalid: " + "; ".join(problems))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Phase 5 freeze manifest (protocol step 9).")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / MANIFEST_PATH)
    args = parser.parse_args(argv)
    if args.output.exists():
        print(f"REFUSED: {args.output.name} already exists; a frozen manifest is never rebuilt in place.",
              file=sys.stderr)
        return 2
    try:
        manifest = build_freeze_manifest()
    except FreezeError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    record = write_result_json(manifest, args.output)
    print(json.dumps(record))
    print(f"code commit {manifest['provenance']['git_commit']}; champion "
          f"{manifest['validation_stage_decisions']['champion_config_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
