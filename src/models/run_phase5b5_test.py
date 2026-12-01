"""Guarded final test evaluation (protocol Section 4.2 step 11; Phase 5B-5c).

**This entry point is the only code that may score or label the test partition.**
It runs once, after the frozen manifest (step 9) and the separate
acknowledgment commit (step 10). It was implemented and tested on synthetic
data only in Phase 5B-5a; it is run on the real data only in Phase 5B-5c.

Order (decisions D1-D12, owner + mentor 2026-12-01):

1. :func:`src.models.phase5b5_guard.check_preconditions` (refusal before any
   data read), then the run lock records a new attempt (D12).
2. Hard stops: NumPy 2.3.2; dataset SHA-256.
3. The dataset is split by ``Time`` alone. The test labels go straight into
   :class:`~src.models.phase5b5_guard.SealedLabels`; the test features keep no
   label column.
4. LR-10 and HGB-14 are refitted on ``T_fit`` (models are never stored). Refit
   gate D8: the validation and ``T_cal`` score summaries must equal the recorded
   grid exactly, and each refitted ``T_cal`` calibrator must equal the
   manifest's A/B exactly. Any mismatch is a hard stop before test scoring.
5. The test features are scored once (``decision_function``).
6. Label-free stage (D3): test score summaries, test K-derived reliability
   edges, fixed-K reviewed sets, alert sets at the frozen thresholds, queue
   reviewed sets and the alert-volume drift check CF1. Written to disk and
   hashed; lock marker ``label_free_done``.
7. Lock marker ``labels_joined``; the labels are unsealed against the hash.
8. Metrics. Every alert or reviewed set used is checked against its label-free
   hash. The pre-registered headline (D11) is assembled first in the output.

Nothing here can change a decision: the champion, thresholds, calibrators and
K grid are read from the manifest; the output is a new file.

Usage, from the repository root (Phase 5B-5c only)::

    python -m src.models.run_phase5b5_test
    python -m src.models.run_phase5b5_test --rerun-reason "..." [--technical-fix]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import CREDITCARD, PROJECT_ROOT, DatasetConfig
from src.data.split import TEST, assign_partitions
from src.data.temporal_windows import split_two_time_windows
from src.data.validation_blocks import assign_blocks, block_edges
from src.evaluation import block_bootstrap as bb
from src.evaluation import calibration as cal
from src.evaluation import cost_thresholds as ct
from src.evaluation import queue as qu
from src.evaluation.capacity import fixed_k_metrics
from src.evaluation.evidence_labels import (
    ASSUMED_SCENARIO_INPUT, MODEL_GENERATED, OBSERVED_DATASET, SIMULATED_OUTCOME, labelled, require_disclosed,
)
from src.evaluation.practical import fixed_k_comparison, scenario_outcomes
from src.models import phase5_grid as grid
from src.models import phase5b2_experiments as px
from src.models import phase5b4_replay as rp
from src.models.phase4_continuity import score_diagnostics
from src.models.phase5_settings import CONDITIONAL_BOOTSTRAP_SEED, OTHER_BOOTSTRAP_SEED, pre_registered_configuration
from src.models.phase5b5_guard import (
    COMPLETED, FAILED, LABEL_FREE_DONE, LABELS_JOINED, Refusal, RunLock, SealedLabels, check_preconditions,
    preserve_partial_outputs,
)
from src.models.phase5b5_plan import (
    D7_WORDING, FINAL_RESULTS_PATH, LABEL_FREE_STAGE_PATH, MANIFEST_PATH, PINNED_DEVELOPMENT_FILES,
    TEST_ELAPSED_HOURS, TEST_END_TIME, TEST_N_FRAUDS, TEST_N_ROWS, TEST_REPLICATES, TEST_SCOPE_STATEMENT,
    TEST_START_TIME, test_evaluation_plan,
)
from src.models.ranking_score import calibrated_logits, ranking_order, ranking_scores
from src.models.run_phase5b2_grid import split_rows
from src.models.run_phase5b3 import evaluate_vector, summarize_pair
from src.reproducibility.dataset import sha256_file, verify_dataset
from src.reproducibility.manifest import (
    canonical_sha256, dumps_strict, git_state, installed_version, utc_now, write_result_json,
)

FAMILY_LABEL = {grid.LR: "LR", grid.HGB: "HGB"}
C_A = "sigmoid_c_a"
ORACLE = "oracle_labels_as_scores"
HEADLINE_KS = (50, 100)
WEAKLY_IDENTIFIED_SLA_HOURS = (4,)
CALIBRATION_EVALUATION_BLOCK_MINUTES = 15
HEADLINE_AP_BLOCK_MINUTES = 15
NOT_AVAILABLE = "not available (no valid calibrator)"
EVIDENCE_SECTIONS = ("test_scope", "headline", "champion_record", "refit_gate", "label_free_stage_record",
                     "ranking", "fixed_k", "fixed_k_workload", "time_based_queue", "cost", "calibration",
                     "carry_forward_checks", "test_isolation")


class HardStop(RuntimeError):
    """A pre-registered stop condition: report it, never work around it."""


@dataclasses.dataclass(frozen=True)
class Replicates:
    """Replicate counts. Real runs use the frozen plan values; smaller values are for synthetic tests only."""
    conditional_primary: int = TEST_REPLICATES["conditional_primary"]
    conditional_sensitivity: int = TEST_REPLICATES["conditional_sensitivity"]
    calibration_evaluation: int = TEST_REPLICATES["calibration_evaluation"]
    iid_continuity: int = TEST_REPLICATES["iid_continuity"]


def _normalized(obj):
    return json.loads(dumps_strict(obj))


def positions_sha256(positions) -> str:
    """SHA-256 of a set of file positions (sorted, little-endian int64)."""
    values = np.sort(np.asarray(positions, dtype=np.int64)).astype("<i8")
    return hashlib.sha256(values.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Inputs: development records and the data split
# ---------------------------------------------------------------------------

def load_development_files(root: Path) -> dict:
    """The three pinned development files the runner reads (their SHA-256 was checked by the guard)."""
    return {relative: json.loads((Path(root) / relative).read_text()) for relative, _ in PINNED_DEVELOPMENT_FILES[:3]}


def split_and_seal(df: pd.DataFrame, config: DatasetConfig) -> dict:
    """Split by ``Time`` alone. Test labels are sealed; the test frame keeps no label column."""
    partitions = assign_partitions(df, config.time_column)
    test_mask = (partitions == TEST).to_numpy()
    test = df.loc[test_mask]
    sealed = SealedLabels((test[config.target_column] == config.positive_label).to_numpy())
    test_features = test.drop(columns=[config.target_column])
    fit_rows, cal_rows, validation, n_removed, max_time = split_rows(df.loc[~test_mask], config)
    if n_removed != 0 or max_time >= TEST_START_TIME:
        raise HardStop("A test-period row reached the development split.")
    return {"fit_rows": fit_rows, "cal_rows": cal_rows, "validation": validation,
            "test_features": test_features, "test_labels": sealed}


def selected_pair(manifest: dict) -> dict:
    """family -> configuration (config_id, family, params), from the manifest only."""
    decisions = manifest["validation_stage_decisions"]
    plan = manifest["test_evaluation_plan"]["frozen_pair"]
    if (decisions["champion_config_id"], decisions["challenger_config_id"]) != (plan["champion"],
                                                                                plan["challenger"]):
        raise HardStop("The manifest's champion pair differs from the frozen test plan.")
    return {family: {"config_id": entry["config_id"], "family": family, "params": entry["params"]}
            for family, entry in decisions["selected_configurations"].items()}


# ---------------------------------------------------------------------------
# Refit and refit gate (D8)
# ---------------------------------------------------------------------------

def refit_pair(split: dict, config: DatasetConfig, manifest: dict) -> dict:
    fitted = {}
    for family, configuration in selected_pair(manifest).items():
        f = grid.fit_configuration(configuration, split["fit_rows"], split["cal_rows"], split["validation"], config)
        expected = manifest["validation_stage_decisions"]["selected_configurations"][family]["effective_params"]
        if _normalized(f["fit_info"]["effective_params"]) != expected:
            raise HardStop(f"{configuration['config_id']}: effective parameters differ from the manifest.")
        fitted[family] = f
    return fitted


def refit_gate(fitted: dict, split: dict, config: DatasetConfig, manifest: dict, recorded_grid: dict) -> dict:
    """D8: exact equality to the recorded grid summaries and to the manifest's calibrators (hard stop)."""
    ops = pre_registered_configuration()["operations"]
    validation, cal_rows = split["validation"], split["cal_rows"]
    y_val = validation[config.target_column].to_numpy()
    times, positions = validation[config.time_column].to_numpy(), validation.index.to_numpy()
    windows = split_two_time_windows(validation[config.time_column]).labels.astype(str).to_numpy()
    y_cal = (cal_rows[config.target_column] == config.positive_label).to_numpy()
    calibration = manifest["validation_stage_decisions"]["calibration"]
    record, calibrators, mismatches = {}, {}, []
    for family, f in fitted.items():
        cid = f["config_id"]
        recorded = recorded_grid["configurations"].get(cid)
        if recorded is None:
            raise HardStop(f"{cid} is not in the recorded grid.")
        track = px.evaluate_track(f["scores"]["validation"]["decision_function"], y_val, times, positions, windows,
                                  ops["fixed_k"], ops["fixed_k_windows"], config.positive_label)
        for key in ("validation", "windows", "score_diagnostics"):
            if _normalized(track[key]) != recorded["tracks"]["track_b_primary"][key]:
                mismatches.append(f"{cid}: validation {key}")
        if _normalized(score_diagnostics(f["scores"]["t_cal"]["decision_function"])) != \
                recorded["t_cal_scores"]["decision_function"]:
            mismatches.append(f"{cid}: T_cal score diagnostics")
        c = cal.primary_calibrator(f["scores"]["t_cal"]["decision_function"], y_cal, True)
        frozen = calibration[family]
        if frozen["status"] == "calibrated":
            if not (c["calibrated"] and (c["A"], c["B"]) == (frozen["A"], frozen["B"])):
                mismatches.append(f"{cid}: T_cal calibrator differs from the manifest A/B")
            calibrators[family] = {"A": frozen["A"], "B": frozen["B"]}
        elif c["calibrated"]:
            mismatches.append(f"{cid}: the manifest says uncalibrated but the refit calibrator is valid")
        record[cid] = {"validation_and_t_cal_summaries_identical": True, "calibration_status": frozen["status"],
                       "A": frozen["A"], "B": frozen["B"], "refit_calibrator_identical": True}
    if mismatches:
        raise HardStop("Refit gate (D8) failed; no test scoring: " + "; ".join(mismatches))
    return {"record": record, "calibrators": calibrators}


# ---------------------------------------------------------------------------
# Label-free stage (D3)
# ---------------------------------------------------------------------------

def test_period(test_features: pd.DataFrame, config: DatasetConfig, expect_frozen_bounds: bool = True) -> dict:
    """Label-free facts of the test period. With ``expect_frozen_bounds`` the last Time must be 172,792."""
    times = test_features[config.time_column].to_numpy()
    first, last = int(times.min()), int(times.max())
    if expect_frozen_bounds and (first < TEST_START_TIME or last != TEST_END_TIME or len(times) != TEST_N_ROWS):
        raise HardStop(f"Test period {first}-{last} with {len(times)} rows differs from the frozen partition.")
    start, end = (TEST_START_TIME, TEST_END_TIME) if expect_frozen_bounds else (first, last)
    return {"start": start, "end": end, "hours": (end - start + 1) / 3600.0, "queue_start": first,
            "queue_end": last, "n_rows": int(len(times)),
            "elapsed_hour_values": sorted({int(t // 3600) % 24 for t in times})}


def _alert_record(mask, positions, hours) -> dict:
    n = int(np.asarray(mask).sum())
    return {"alerts": n, "alerts_per_hour": n / hours, "positions_sha256": positions_sha256(positions[mask])}


def validation_alerts_at_score_k(recorded_grid: dict, cid: str) -> dict:
    """Validation rows with score >= score@K, from the recorded tie report (no validation rescoring)."""
    out = {}
    for row in recorded_grid["configurations"][cid]["tracks"]["track_b_primary"]["validation"]["fixed_k"]:
        ties = row["ties"]
        out[int(row["k"])] = int(row["k"] - ties["n_tied_inside_top_k"] + ties["n_tied_at_boundary"])
    return out


def label_free_stage(test_scores: dict, test_features: pd.DataFrame, config: DatasetConfig, manifest: dict,
                     files: dict, period: dict) -> dict:
    """Everything computed from test scores before any test label is read. Takes no labels."""
    ops = pre_registered_configuration()["operations"]
    ks = ops["fixed_k"]
    decisions = manifest["validation_stage_decisions"]
    times, positions = test_features[config.time_column].to_numpy(), test_features.index.to_numpy()
    hours = period["hours"]
    grid_file, phase5b4 = files[PINNED_DEVELOPMENT_FILES[0][0]], files[PINNED_DEVELOPMENT_FILES[2][0]]
    validation_hours = phase5b4["data"]["validation"]["duration_hours"]
    models, drift_k, drift_r, queues = {}, {}, {}, []
    for family, scores in test_scores.items():
        cid = decisions["selected_configurations"][family]["config_id"]
        order = ranking_order(scores, times, positions)
        edges = cal.k_derived_score_edges(scores, times, positions, ks)
        calibration = decisions["calibration"][family]
        empirical, bayes = [], []
        for row in decisions["empirical_thresholds_per_cost_ratio"][family]:
            mask = ct.alerted(scores, row["threshold_decision_function"])
            empirical.append({"R": row["R"], "threshold_decision_function": row["threshold_decision_function"],
                              "review_none": row["review_none"], **_alert_record(mask, positions, hours)})
        if calibration["status"] == "calibrated":
            z = calibrated_logits(scores, calibration["A"], calibration["B"])
            for row in decisions["bayes_thresholds_per_cost_ratio"][family]:
                mask = z >= row["calibrated_logit_threshold"]
                bayes.append({"R": row["R"], "calibrated_logit_threshold": row["calibrated_logit_threshold"],
                              **_alert_record(mask, positions, hours)})
        else:
            bayes = {"status": NOT_AVAILABLE}
        models[cid] = {
            "family": family,
            "score_diagnostics": score_diagnostics(scores),
            "test_k_derived_edges": edges,
            "fixed_k_reviewed_sets": [{"k": int(k), "positions_sha256": positions_sha256(positions[order[:k]])}
                                      for k in ks],
            "empirical_threshold_alert_sets": labelled(SIMULATED_OUTCOME, {"by_R": empirical}),
            "bayes_threshold_alert_sets": labelled(SIMULATED_OUTCOME, {"by_R": bayes}),
        }
        val_alerts = validation_alerts_at_score_k(grid_file, cid)
        rows = []
        for edge in decisions["reliability_k_derived_edges"]["validation"][family]:
            k = edge["k"]
            mask = scores >= edge["score_at_k"]
            test_rate, val_rate = int(mask.sum()) / hours, val_alerts[k] / validation_hours
            rows.append({"k": k, "validation_score_at_k": edge["score_at_k"],
                         "validation_alerts": val_alerts[k], "validation_alerts_per_hour": val_rate,
                         **{f"test_{key}": v for key, v in _alert_record(mask, positions, hours).items()},
                         "ratio_test_to_validation_alerts_per_hour": test_rate / val_rate})
        drift_k[cid] = rows
        val_rows = phase5b4["step5_per_r_thresholds"]["by_model"][cid]["review_cost"]
        r_rows = []
        for test_row, val_row in zip(empirical, val_rows):
            val_rate = val_row["empirical_cost_minimizing"]["alerts_per_hour"]
            r_rows.append({"R": test_row["R"], "validation_alerts_per_hour": val_rate,
                           "test_alerts_per_hour": test_row["alerts_per_hour"],
                           "ratio_test_to_validation_alerts_per_hour":
                               (test_row["alerts_per_hour"] / val_rate) if val_rate else None})
        drift_r[cid] = r_rows
    for c in ops["queue_capacity_per_hour"]:
        for s in ops["sla_hours"]:
            by_model = {}
            for family, scores in test_scores.items():
                cid = decisions["selected_configurations"][family]["config_id"]
                sim = qu.simulate_queue(scores, times, positions, qu.slot_seconds(c), int(round(s * 3600)),
                                        period["queue_start"], period["queue_end"], drain=True)
                reviewed = sim["status"] == qu.REVIEWED
                drained = ~np.isnan(sim["drain_review_time"])
                by_model[cid] = {"n_slots": int(len(sim["slots"])), "n_reviewed": int(reviewed.sum()),
                                 "n_idle_slots": int(sim["idle"].sum()),
                                 "reviewed_positions_sha256": positions_sha256(positions[reviewed]),
                                 "drain_reviewed_positions_sha256": positions_sha256(positions[drained])}
            queues.append({"queue_capacity_per_hour": c, "sla_hours": s, "by_model": by_model})
    return {
        "stage": "label-free (decision D3): computed from test scores, Time and file position only; no test "
                 "label was read before this file was written and hashed",
        "manifest_blob_sha256": None,  # filled by the caller
        "test_period": labelled(OBSERVED_DATASET, {
            "time": [period["start"], period["end"]], "hours": hours, "n_rows": period["n_rows"],
            "observed_first_and_last_time": [period["queue_start"], period["queue_end"]],
            "elapsed_hour_values": period["elapsed_hour_values"]}),
        "models": labelled(MODEL_GENERATED, models),
        "queue_reviewed_sets": labelled(SIMULATED_OUTCOME, {"scenarios": queues}),
        "cf1_alert_volume_drift": labelled(MODEL_GENERATED, {
            "what": "carry-forward check CF1 (descriptive, no cutoff): test alerts per hour at frozen validation "
                    "thresholds against the validation alerts per hour",
            "validation_duration_hours": validation_hours, "test_duration_hours": hours,
            "at_validation_score_at_k": drift_k,
            "at_frozen_empirical_cost_thresholds": labelled(SIMULATED_OUTCOME, {"by_model": drift_r})}),
    }


# ---------------------------------------------------------------------------
# Metrics after the join
# ---------------------------------------------------------------------------

def fixed_k_value_captured(positive, scores, times, positions, amounts, ks) -> list[dict]:
    """Share of fraud amount among the K reviewed rows; leave-largest-out drops the single largest fraud
    amount from both numerator and denominator, with the same reviewed set (convention fixed before test)."""
    y = np.asarray(positive, dtype=bool)
    amounts = np.asarray(amounts, dtype=np.float64)
    order = ranking_order(scores, times, positions)
    total = float(amounts[y].sum())
    frauds = np.flatnonzero(y)
    largest = int(frauds[np.argmax(amounts[frauds])]) if frauds.size else None
    rows = []
    for k in ks:
        top = order[:k]
        hit = top[y[top]]
        captured = float(amounts[hit].sum())
        row = {"k": int(k), "fraud_value_captured": captured / total if total > 0 else None}
        if largest is not None:
            rest_total = total - float(amounts[largest])
            rest = captured - (float(amounts[largest]) if largest in set(hit.tolist()) else 0.0)
            row["leave_largest_out"] = {"largest_fraud_reviewed": bool(largest in set(hit.tolist())),
                                        "fraud_value_captured": rest / rest_total if rest_total > 0 else None}
        rows.append(row)
    return rows


def _ranges(results: list[dict], keys) -> dict:
    out = {}
    for key in keys:
        values = [r[key] for r in results if r.get(key) is not None
                  and not (isinstance(r[key], float) and math.isnan(r[key]))]
        out[key] = [min(values), max(values)] if values else None
    return out


def cost_with_ranges(window: rp.Window, mask, r: float, hours: float) -> dict:
    """Operating point at one alert set plus leave-one-15-min-block-out and leave-one-burst-out ranges (D5).

    The nominal period and its duration are kept when rows are left out (approved 5B-4 convention)."""
    def point(keep):
        p = ct.operating_point(window.positive[keep], mask[keep], [r], hours)
        return {"alerts": p["alerts"], "tp": p["tp"], "precision": p["precision"], "recall": p["recall"],
                "cost_per_hour_in_review_units": p["by_R"][0]["cost_per_hour_in_review_units"]}

    full = np.ones(len(mask), dtype=bool)
    edges = block_edges(window.start, window.end, rp.LEAVE_OUT_BLOCK_SECONDS)
    blocks = assign_blocks(window.times, edges)
    by_block = [point(blocks != j) for j in range(len(edges) - 1)]
    bursts = rp.fraud_bursts(window.times, window.positive)
    by_burst = []
    for rows in bursts:
        keep = full.copy()
        keep[rows] = False
        by_burst.append(point(keep))
    keys = ("alerts", "tp", "precision", "recall", "cost_per_hour_in_review_units")
    full_point = ct.operating_point(window.positive, mask, [r], hours)
    return {"point": {k: v for k, v in full_point.items() if k != "by_R"} | {
                "cost_in_review_units": full_point["by_R"][0]["cost_in_review_units"],
                "cost_per_hour_in_review_units": full_point["by_R"][0]["cost_per_hour_in_review_units"],
                "no_review_cost_per_hour": full_point["by_R"][0]["no_review_cost_per_hour"],
                "oracle_cost_per_hour_same_alerts": full_point["by_R"][0]["oracle_cost_per_hour_same_alerts"]},
            "leave_one_15min_block_out": {"n_blocks": len(by_block), "range": _ranges(by_block, keys)},
            "leave_one_burst_out": {"n_bursts": len(bursts), "range": _ranges(by_burst, keys)}}


def _check_hash(observed: str, expected: str, what: str) -> None:
    if observed != expected:
        raise HardStop(f"{what}: the set used after the join differs from its label-free hash.")


def evaluate(y, test_scores: dict, split: dict, config: DatasetConfig, manifest: dict, files: dict,
             calibrators: dict, label_free: dict, period: dict, replicates: Replicates) -> dict:
    """All post-join sections. ``y`` is the unsealed boolean label vector of the test rows."""
    settings = pre_registered_configuration()
    ops, cb = settings["operations"], settings["uncertainty"]["conditional_bootstrap"]
    ks, r_grid, review_minutes = ops["fixed_k"], ops["review_cost_ratio_R"], ops["review_minutes"]
    decisions = manifest["validation_stage_decisions"]
    test = split["test_features"]
    times, positions = test[config.time_column].to_numpy(), test.index.to_numpy()
    amounts = test["Amount"].to_numpy()
    start, end, hours = period["start"], period["end"], period["hours"]
    cid = {f: decisions["selected_configurations"][f]["config_id"] for f in test_scores}
    lr, hgb = grid.LR, grid.HGB
    n_frauds = int(y.sum())
    phase5b3, phase5b4 = files[PINNED_DEVELOPMENT_FILES[1][0]], files[PINNED_DEVELOPMENT_FILES[2][0]]
    lf_models = label_free["models"]
    timings: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name):
        nonlocal clock
        now = time.perf_counter()
        timings[name], clock = now - clock, now

    # --- the sets used must be the label-free ones --------------------------------------------------
    for family, scores in test_scores.items():
        lf = lf_models[cid[family]]
        order = ranking_order(scores, times, positions)
        for row in lf["fixed_k_reviewed_sets"]:
            _check_hash(positions_sha256(positions[order[:row["k"]]]), row["positions_sha256"],
                        f"{cid[family]} fixed-K {row['k']}")
        if _normalized(cal.k_derived_score_edges(scores, times, positions, ks)) != lf["test_k_derived_edges"]:
            raise HardStop(f"{cid[family]}: test K-derived edges changed after the join.")

    # --- test scope ----------------------------------------------------------------------------------
    scope = {"statement": TEST_SCOPE_STATEMENT, "n_rows": int(len(y)), "n_frauds": n_frauds,
             "prevalence": n_frauds / len(y), "time": [start, end],
             "elapsed_hour_values": period["elapsed_hour_values"],
             "matches_phase3_record": {"n_rows": len(y) == TEST_N_ROWS, "n_frauds": n_frauds == TEST_N_FRAUDS,
                                       "elapsed_hours": period["elapsed_hour_values"] == list(TEST_ELAPSED_HOURS)}}

    # --- ranking: AP, ROC-AUC, dummy, paired bootstrap -----------------------------------------------
    fit_rows = split["fit_rows"]
    features = list(grid.model_features())
    dummy = DummyClassifier(strategy="prior").fit(fit_rows[features], fit_rows[config.target_column])
    dummy_scores = dummy.predict_proba(test[features])[:, list(dummy.classes_).index(config.positive_label)]
    ranked = {f: bb.RankedScores(test_scores[f], y, times, positions, True) for f in (lr, hgb)}
    observed = {"ap": {f: ranked[f].average_precision() for f in (lr, hgb)},
                "tp_at_k": {f: ranked[f].tp_at_k(ks) for f in (lr, hgb)}}
    observed["delta_ap"] = observed["ap"][hgb] - observed["ap"][lr]
    # recorded cross-check, not a post-join hard stop (a stop here would force a D12 deviation)
    ap_cross_check = {cid[f]: {"scikit_learn_average_precision": float(average_precision_score(y, test_scores[f])),
                               "abs_difference": abs(float(average_precision_score(y, test_scores[f]))
                                                     - observed["ap"][f])} for f in (lr, hgb)}
    schemes = ((bb.CBB, replicates.conditional_primary, "primary"),
               (bb.MBB, replicates.conditional_sensitivity, "sensitivity"),
               (bb.STATIONARY, replicates.conditional_sensitivity, "sensitivity"))
    bootstrap = {}
    for scheme, n_rep, role in schemes:
        bootstrap[scheme] = {"role": role, "n_replicates": n_rep, "seed": CONDITIONAL_BOOTSTRAP_SEED,
                             "by_block_minutes": {}}
        for minutes in cb["block_minutes_reported"]:
            rep = bb.paired_block_bootstrap(ranked, y, times, start, end, scheme, minutes * 60, n_rep,
                                            CONDITIONAL_BOOTSTRAP_SEED, ks, True)
            bootstrap[scheme]["by_block_minutes"][str(minutes)] = summarize_pair(rep, observed, ks, n_frauds)
    cbb = bootstrap[bb.CBB]["by_block_minutes"]
    jackknife = bb.block_jackknife(ranked, (hgb, lr), times, start, end, CALIBRATION_EVALUATION_BLOCK_MINUTES * 60)
    iid = bb.stratified_iid_bootstrap(ranked, y, replicates.iid_continuity, OTHER_BOOTSTRAP_SEED, True)
    lap("ranking_and_paired_bootstrap")

    # --- fixed-K -------------------------------------------------------------------------------------
    names = {f: cid[f] for f in (lr, hgb)}
    comparison = fixed_k_comparison(y.astype(int), {names[f]: test_scores[f] for f in (lr, hgb)}, times, positions,
                                    ks, names[lr], names[hgb], 1)
    for row, boot_row in zip(comparison["equal_alert_volume_comparison"],
                             cbb[str(HEADLINE_AP_BLOCK_MINUTES)]["delta_at_k_hgb_minus_lr"]):
        row["paired_block_bootstrap_delta_tp"] = {
            "scheme": "cbb", "block_minutes": HEADLINE_AP_BLOCK_MINUTES,
            "n_replicates": replicates.conditional_primary,
            **{k: boot_row["delta_tp"].get(k) for k in ("lower", "upper", "mean", "share_at_or_below_zero",
                                                        "n_valid")}}
    for name, rows in comparison["by_model"].items():
        values = fixed_k_value_captured(y, test_scores[lr if name == names[lr] else hgb], times, positions,
                                        amounts, ks)
        for row, value in zip(rows, values):
            row["alerts_per_hour"] = row["k"] / hours
            row["fp_per_tp"] = (row["fp"] / row["tp"]) if row["tp"] else None
            row.update({k: v for k, v in value.items() if k != "k"})
    workload = scenario_outcomes(comparison, r_grid, review_minutes, hours)
    lap("fixed_k")

    # --- time-based queue (D5, D10) ------------------------------------------------------------------
    window = rp.Window(name="test", positive=y, times=times, positions=positions, amounts=amounts,
                       scores={names[f]: test_scores[f] for f in (lr, hgb)},
                       start=period["queue_start"], end=period["queue_end"])
    oracle = qu.oracle_scores(y)
    scenarios = []
    for lf_row in label_free["queue_reviewed_sets"]["scenarios"]:
        c, s = lf_row["queue_capacity_per_hour"], lf_row["sla_hours"]
        by_model = {}
        for f in (lr, hgb):
            sim = qu.simulate_queue(test_scores[f], times, positions, qu.slot_seconds(c), int(round(s * 3600)),
                                    window.start, window.end, drain=True)
            _check_hash(positions_sha256(positions[sim["status"] == qu.REVIEWED]),
                        lf_row["by_model"][names[f]]["reviewed_positions_sha256"], f"{names[f]} queue c={c} s={s}")
            by_model[names[f]] = rp.queue_with_ranges(window, test_scores[f], c, s)
        by_model[ORACLE] = {"point": qu.run_queue(oracle, times, positions, y, c, s, window.start, window.end,
                                                  amounts)}
        tp_lr, tp_hgb = by_model[names[lr]]["point"]["tp"], by_model[names[hgb]]["point"]["tp"]
        scenarios.append({"queue_capacity_per_hour": c, "sla_hours": s, "slot_seconds": qu.slot_seconds(c),
                          "weakly_identified": s in WEAKLY_IDENTIFIED_SLA_HOURS, "by_model": by_model,
                          "cf4_frauds_caught_hgb_minus_lr": tp_hgb - tp_lr})
    lap("time_based_queue")

    # --- cost at the frozen thresholds (D4: no test optimum; D5 ranges) ------------------------------
    cost_models = {}
    for f in (lr, hgb):
        lf = lf_models[names[f]]
        scores = test_scores[f]
        rows = []
        bayes_rows = decisions["bayes_thresholds_per_cost_ratio"][f]
        for i, frozen in enumerate(decisions["empirical_thresholds_per_cost_ratio"][f]):
            r = frozen["R"]
            mask = ct.alerted(scores, frozen["threshold_decision_function"])
            _check_hash(positions_sha256(positions[mask]),
                        lf["empirical_threshold_alert_sets"]["by_R"][i]["positions_sha256"], f"{names[f]} R={r}")
            row = {"R": r, "empirical_threshold_frozen_on_validation": {
                "threshold_decision_function": frozen["threshold_decision_function"],
                "review_none": frozen["review_none"], **cost_with_ranges(window, mask, r, hours)}}
            if f in calibrators:
                bayes = bayes_rows[i]
                b_mask = calibrated_logits(scores, calibrators[f]["A"], calibrators[f]["B"]) >= \
                    bayes["calibrated_logit_threshold"]
                _check_hash(positions_sha256(positions[b_mask]),
                            lf["bayes_threshold_alert_sets"]["by_R"][i]["positions_sha256"], f"{names[f]} Bayes R={r}")
                row["bayes_threshold"] = {"probability_threshold": bayes["probability_threshold"],
                                          **cost_with_ranges(window, b_mask, r, hours)}
                e, b = row["empirical_threshold_frozen_on_validation"]["point"], row["bayes_threshold"]["point"]
                row["cf3_empirical_minus_bayes"] = {
                    "delta_alerts": e["alerts"] - b["alerts"], "delta_tp": e["tp"] - b["tp"],
                    "delta_cost_per_hour": e["cost_per_hour_in_review_units"] - b["cost_per_hour_in_review_units"]}
            else:
                row["bayes_threshold"] = {"status": NOT_AVAILABLE}
            rows.append(row)
        cost_models[names[f]] = rows
    lap("cost")

    # --- calibration (C-A sigmoid only, D9) ----------------------------------------------------------
    calibration, vectors = {}, {}
    for f in (lr, hgb):
        label = FAMILY_LABEL[f]
        if f not in calibrators:
            calibration[label] = {"status": NOT_AVAILABLE}
            continue
        z = calibrated_logits(test_scores[f], calibrators[f]["A"], calibrators[f]["B"])
        p = expit(z)
        edges = lf_models[names[f]]["test_k_derived_edges"]
        band_index, band_labels = cal.k_band_index(test_scores[f], edges)
        calibration[label] = {"config_id": names[f], "test": evaluate_vector(y, p, z, band_index, band_labels),
                              "ranking_preserved": {
                                  "average_precision_uncalibrated_score": observed["ap"][f],
                                  "average_precision_calibrated_logit": float(average_precision_score(y, z))}}
        vectors[f"{label}/{C_A}"] = {"probabilities": p, "logits": z, "fit_metrics": True}
    primary = [f"{FAMILY_LABEL[f]}/{C_A}" for f in (lr, hgb)]
    pairs = [(primary[0], primary[1])] if all(n in vectors for n in primary) else []
    evaluation_bootstrap = (cal.calibration_evaluation_bootstrap(
        vectors, y, times, start, end, CALIBRATION_EVALUATION_BLOCK_MINUTES * 60, replicates.calibration_evaluation,
        CONDITIONAL_BOOTSTRAP_SEED, pairs=pairs, positive_label=True) if vectors else {})
    lap("calibration")

    # --- carry-forward checks (D6) -------------------------------------------------------------------
    validation_oe = {}
    for f in (lr, hgb):
        label = FAMILY_LABEL[f]
        block = phase5b3["calibration"]["evaluation"][label].get(C_A, {})
        validation_oe[label] = block.get("validation", {}).get("observed_expected", {}).get("ratio")
    cf3_oe = {}
    for f in (lr, hgb):
        label = FAMILY_LABEL[f]
        if f not in calibrators:
            cf3_oe[label] = {"status": NOT_AVAILABLE}
            continue
        boot = evaluation_bootstrap["by_vector"][f"{label}/{C_A}"]
        cf3_oe[label] = {"validation_observed_expected": validation_oe[label],
                         "test_observed_expected": calibration[label]["test"]["observed_expected"],
                         "test_cbb_15_min": boot["observed_expected"]}
    carry_forward = labelled(MODEL_GENERATED, {
        "role": "pre-registered report-only checks (D6); descriptive, no cutoff, nothing tuned",
        "CF1_alert_volume_drift": {"computed_in": "label-free stage (before the join)",
                                   "label_free_record": "label_free_stage_record.cf1_alert_volume_drift"},
        "CF2_lr_selection_instability": (
            "validation-stage limitation: on W1 the LR selection was LR-12, on full validation LR-10 (5B-4). "
            "No other LR configuration is scored on test, so test cannot speak to it."),
        "CF3_under_prediction": {"observed_expected": cf3_oe,
                                 "bayes_vs_empirical": "see cost.by_model[*][*].cf3_empirical_minus_bayes"},
        "CF4_operational_equivalence": {
            "delta_tp_at_equal_k": [{"k": row["k"], "delta_tp_hgb_minus_lr": row["delta_tp_candidate_minus_baseline"],
                                     "tie_sensitive": row["tie_sensitive"],
                                     "paired_cbb_15_min": row["paired_block_bootstrap_delta_tp"]}
                                    for row in comparison["equal_alert_volume_comparison"]],
            "queue": labelled(SIMULATED_OUTCOME, {"frauds_caught_hgb_minus_lr": [
                {"queue_capacity_per_hour": s["queue_capacity_per_hour"], "sla_hours": s["sla_hours"],
                 "difference": s["cf4_frauds_caught_hgb_minus_lr"]} for s in scenarios]})},
    })

    # --- headline (D11): built last, placed first ----------------------------------------------------
    lr_ap = cbb[str(HEADLINE_AP_BLOCK_MINUTES)]["ap"][FAMILY_LABEL[lr]]
    lr_rows = {row["k"]: row for row in comparison["by_model"][names[lr]]}
    h2 = []
    for k in HEADLINE_KS:
        row = lr_rows[k]
        ties = row["ties"]
        h2.append({"k": k, "tp": row["tp"], "precision_at_k": row["precision_at_k"], "recall_at_k": row["recall_at_k"],
                   "tie_range_tp": [ties["tp_min"], ties["tp_max"]],
                   "tie_range_precision": [ties["tp_min"] / k, ties["tp_max"] / k],
                   "tie_range_recall": [ties["tp_min"] / n_frauds, ties["tp_max"] / n_frauds] if n_frauds else None,
                   "tie_sensitive": ties["tie_sensitive"]})
    envelope = {}
    for m in pre_registered_configuration()["uncertainty"]["conditional_bootstrap"]["e1_envelope_block_minutes"]:
        d = cbb[str(m)]["delta_ap_hgb_minus_lr"]
        envelope[str(m)] = {k: d.get(k) for k in ("lower", "upper", "n_valid", "share_at_or_below_zero")}
    headline = labelled(MODEL_GENERATED, {
        "rule": "D11: pre-registered before any test scoring; the report leads with exactly these results; "
                "everything else is secondary or descriptive",
        "partition": f"test (final), {len(y):,} rows, {n_frauds} frauds",
        "H1_lr10_average_precision": {"config_id": names[lr], "average_precision": observed["ap"][lr],
                                      "cbb_15_min_95": [lr_ap.get("lower"), lr_ap.get("upper")],
                                      "n_valid_replicates": lr_ap.get("n_valid"), "tag": "final"},
        "H2_lr10_precision_recall_at_k": {"config_id": names[lr], "rows": h2, "tag": "final"},
        "H3_paired_delta_ap_hgb_minus_lr": {
            "pair": [names[hgb], names[lr]], "delta_ap": observed["delta_ap"],
            "cbb_envelope_95_by_block_minutes": envelope,
            "label": "confirmatory; it cannot change the champion", "statement": D7_WORDING, "tag": "final"},
    })
    lap("assembly")

    return {
        "headline": headline,
        "test_scope": labelled(OBSERVED_DATASET, scope),
        "ranking": labelled(MODEL_GENERATED, {
            "score": "uncalibrated decision_function (AP is never computed on calibrated scores)",
            "average_precision": {names[f]: observed["ap"][f] for f in (lr, hgb)},
            "average_precision_cross_check_scikit_learn": ap_cross_check,
            "roc_auc_context_only": {names[f]: float(roc_auc_score(y, test_scores[f])) for f in (lr, hgb)},
            "reference_dummy_prior": {"average_precision": float(average_precision_score(y, dummy_scores)),
                                      "note": "constant score fitted on T_fit; AP equals test prevalence"},
            "delta_ap_hgb_minus_lr": observed["delta_ap"],
            "paired_block_bootstrap": {
                "role": "confirmatory comparison on test (no selection used test); conditional on the frozen pair",
                "period": [start, end], "conventions": "D7 of 5B-3: zero-fraud replicates dropped and counted; "
                                                       "fresh default_rng(0) per (scheme, block length)",
                "schemes": bootstrap},
            "block_jackknife_15_min": jackknife,
            "iid_stratified_continuity": {
                "role": "continuity only; ignores temporal dependence", "seed": OTHER_BOOTSTRAP_SEED,
                "delta_ap_hgb_minus_lr": bb.interval_summary(iid["ap"][hgb] - iid["ap"][lr], observed["delta_ap"])},
            "statement": D7_WORDING}),
        "fixed_k": comparison,
        "fixed_k_workload": workload,
        "time_based_queue": labelled(SIMULATED_OUTCOME, {
            "definition": "protocol Section 9.3 event ordering; queue clock = first and last test Time",
            "uncertainty": "point estimates with leave-one-15-min-block-out and leave-one-burst-out ranges (D5); "
                           "ranges are not confidence intervals",
            "sla_4h_note": "SLA 4 h is weakly identified on a 5.96-hour test period (D10); see the drain sensitivity",
            "oracle": "labels as scores; a label-based reference ceiling, not a model",
            "scenarios": scenarios}),
        "cost": labelled(SIMULATED_OUTCOME, {
            "rules": {"empirical": "threshold frozen on validation (owner decision D3), applied unchanged",
                      "bayes": "p* = 1/R on the frozen T_cal sigmoid (z >= logit(1/R))",
                      "no_test_optimum": "no retrospective test optimum or regret is computed (D4)"},
            "assumed_inputs": labelled(ASSUMED_SCENARIO_INPUT, {"review_cost_ratio_R": [float(r) for r in r_grid]}),
            "by_model": cost_models}),
        "calibration": labelled(MODEL_GENERATED, {
            "method": "frozen C-A sigmoid only (D9); no recalibration",
            "by_model": calibration,
            "evaluation_bootstrap_B": {"scheme": "CBB", "block_minutes": CALIBRATION_EVALUATION_BLOCK_MINUTES,
                                       "n_replicates": replicates.calibration_evaluation, **evaluation_bootstrap},
            "small_sample_limit": f"{n_frauds} test frauds: O/E cannot separate miscalibration of roughly 25-30% "
                                  "from noise"}),
        "carry_forward_checks": carry_forward,
        "_timings": timings,
    }


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def execute(df: pd.DataFrame, config: DatasetConfig, manifest: dict, files: dict, lock: RunLock, root: Path,
            guard_record: dict, replicates: Replicates | None = None, expect_frozen_bounds: bool = True) -> dict:
    """Steps 3-8 of the module docstring. The lock must hold a 'started' attempt."""
    replicates = replicates or Replicates()
    root = Path(root)
    timings: dict[str, float] = {}
    clock = time.perf_counter()
    split = split_and_seal(df, config)
    del df
    sealed: SealedLabels = split["test_labels"]
    fitted = refit_pair(split, config, manifest)
    gate = refit_gate(fitted, split, config, manifest, files[PINNED_DEVELOPMENT_FILES[0][0]])
    timings["refit_and_gate"] = time.perf_counter() - clock

    test = split["test_features"]
    if config.target_column in test.columns:
        raise HardStop("The test feature frame carries the label column.")
    period = test_period(test, config, expect_frozen_bounds)
    features = list(grid.model_features())
    test_scores = {f: ranking_scores(fitted[f]["pipeline"], test[features], config.positive_label)
                   for f in (grid.LR, grid.HGB)}

    clock = time.perf_counter()
    stage = label_free_stage(test_scores, test, config, manifest, files, period)
    stage["manifest_blob_sha256"] = guard_record["manifest_blob_sha256"]
    label_free_path = root / LABEL_FREE_STAGE_PATH
    write_result_json(stage, label_free_path)
    label_free_sha = sha256_file(label_free_path)
    lock.mark(LABEL_FREE_DONE, label_free_sha256=label_free_sha)
    timings["label_free_stage"] = time.perf_counter() - clock

    lock.mark(LABELS_JOINED)
    y = sealed.reveal(label_free_path, label_free_sha, lock).astype(bool)
    stage = json.loads(label_free_path.read_text())
    sections = evaluate(y, test_scores, split, config, manifest, files, gate["calibrators"], stage, period,
                        replicates)
    timings.update(sections.pop("_timings"))
    decisions = manifest["validation_stage_decisions"]
    results = {
        "headline": sections.pop("headline"),
        "test_scope": sections.pop("test_scope"),
        "champion_record": labelled(MODEL_GENERATED, {
            "champion": decisions["champion"], "champion_config_id": decisions["champion_config_id"],
            "challenger_config_id": decisions["challenger_config_id"],
            "source": f"{MANIFEST_PATH} (decided at protocol step 7 by E1 + E2 only)",
            "statement": D7_WORDING}),
        "refit_gate": labelled(MODEL_GENERATED, {
            "rule": "D8: exact equality to the recorded grid summaries and to the manifest A/B; hard stop otherwise",
            "passed": True, "by_model": gate["record"]}),
        "label_free_stage_record": labelled(MODEL_GENERATED, {
            "file": LABEL_FREE_STAGE_PATH, "sha256": label_free_sha,
            "written_before_labels_joined": True,
            "test_k_derived_edges": {stage["models"][m]["family"]: stage["models"][m]["test_k_derived_edges"]
                                     for m in stage["models"] if m != "evidence_class"},
            "cf1_alert_volume_drift": stage["cf1_alert_volume_drift"]}),
        **sections,
        "test_isolation": labelled(OBSERVED_DATASET, {
            "statement": "The test labels were sealed at the split and unsealed only after the label-free stage "
                         "was written, hashed and the 'labels_joined' marker recorded. Every alert and reviewed "
                         "set used after the join matched its label-free hash.",
            "guard": guard_record}),
        "not_run_on_test": manifest["test_evaluation_plan"]["not_run_on_test"],
        "runtime_seconds": timings,
    }
    require_disclosed(results, EVIDENCE_SECTIONS)
    return results


def check_environment() -> None:
    if np.__version__ != "2.3.2":
        raise HardStop(f"NumPy {np.__version__} found; seeded draws are verified only for NumPy 2.3.2.")


def guarded_run(root: Path = PROJECT_ROOT, rerun_reason: str | None = None, technical_fix: bool = False,
                config: DatasetConfig = CREDITCARD) -> dict:
    """The whole step 11. Writes the final result file and closes the lock."""
    root = Path(root)
    pre = check_preconditions(root, MANIFEST_PATH, rerun_reason, technical_fix)
    manifest, record = pre["manifest"], pre["record"]
    now = time.time()
    if now <= record["acknowledgement_commit_unix_time"]:
        raise Refusal("clock_before_acknowledgement", "The run time is not after the acknowledgment commit.")
    lock = RunLock(root)
    previous = lock.last_attempt()
    moved = preserve_partial_outputs(root, previous["attempt"]) if previous else []
    attempt = lock.begin({**record["attempt"], "head_commit": record["head_commit"],
                          "manifest_blob_sha256": record["manifest_blob_sha256"],
                          "guarded_code_changed_since_code_commit": record["guarded_code_changed_since_code_commit"],
                          "preserved_partial_outputs": moved})
    try:
        check_environment()
        dataset = verify_dataset(config.path)
        if dataset["status"] != "ok":
            raise HardStop(f"Dataset SHA-256 check failed: {dataset['status']}.")
        files = load_development_files(root)
        guard_record = {**record, "run_started_unix_time": now, "run_started_utc": attempt["started_at_utc"],
                        "attempt_number": attempt["attempt"]}
        results = execute(pd.read_csv(config.path), config, manifest, files, lock, root, guard_record)
        output = {
            "phase": "5B-5c: final test evaluation (protocol Section 4.2 step 11)",
            "result_type": "final (test); scored once with the frozen pipelines; never feeds back",
            "plan": "test_evaluation_plan of the freeze manifest (D1-D12)",
            "provenance": {"dataset": dataset, "git": git_state(root),
                           "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                           "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                                           "scipy": installed_version("scipy"), "matplotlib": matplotlib.__version__},
                           "seeds": pre_registered_configuration()["seeds"],
                           "pre_registered_configuration_sha256": canonical_sha256(pre_registered_configuration()),
                           "test_evaluation_plan_sha256": canonical_sha256(test_evaluation_plan())},
            **results,
        }
        written = write_result_json(output, root / FINAL_RESULTS_PATH)
        lock.mark(COMPLETED, final_results_sha256=sha256_file(root / FINAL_RESULTS_PATH), completed_at_utc=utc_now())
        return {"written": written, "output": output}
    except BaseException as error:
        lock.mark(FAILED, error=f"{type(error).__name__}: {error}"[:4000])
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5B-5c: the guarded, single final test evaluation.")
    parser.add_argument("--rerun-reason", default=None, help="Required for any rerun after a failed attempt (D12).")
    parser.add_argument("--technical-fix", action="store_true",
                        help="Rerun after a failure that happened once labels were joined (D12 deviation).")
    args = parser.parse_args(argv)
    try:
        run = guarded_run(rerun_reason=args.rerun_reason, technical_fix=args.technical_fix)
    except Refusal as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return 3
    except HardStop as stop:
        print(f"HARD STOP: {stop}", file=sys.stderr)
        return 2
    print(f"wrote {run['written']['path']} ({run['written']['bytes']} bytes, {run['written']['status']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
