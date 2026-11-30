"""Runner for Phase 5B-4: completion of protocol step 5 (part A) and the W1 -> W2 replay (part B).

Part A (the part of protocol Section 4.2 step 5 deferred in 5B-3, decision D3)
on full validation, for the champion LR-10 and the challenger HGB-14:

1. the time-based online queue (Section 9.3) in the 12 frozen scenarios, with
   the label-based oracle ceiling and the drain sensitivity;
2. the bucketed top-k cross-check (Section 9.4) over start offsets 0/15/30/45 min;
3. the recall gap against fixed-K at the same review budget (Section 9.5);
4. per-R thresholds [H]: Bayes ``p* = 1/R`` on calibrated p, the empirical
   cost-minimizing threshold (owner decision D3), break-even R, and the
   classical FP/FN formulation as an appendix.

These are development results and inputs to the later freeze manifest. They
do not touch the champion decision, which is quoted read-only from
``reports/phase5b3_results.json``.

Hard stops (never worked around): dataset SHA-256 mismatch; any recomputed
score summary differing from ``reports/phase5b2_grid_results.json``; any
calibrator of the selected pair differing from the 5B-3 record.

Test rows are removed by ``Time`` alone before any label is read; the test
partition is never fitted, scored or evaluated here.

Part B is the W1 -> W2 decision replay (protocol step 8, Section 10;
:mod:`src.models.phase5b4_replay`), written under the separate key
``temporal_transfer_diagnostic``. It is a diagnostic: it reads the recorded
champion only to report agreement and can never change it.

Usage, from the repository root::

    python -m src.models.run_phase5b4 [--output reports/phase5b4_results.json]
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn

from src.config import CREDITCARD, PROJECT_ROOT, DatasetConfig
from src.data.temporal_windows import split_two_time_windows
from src.evaluation import calibration as cal
from src.evaluation import cost_thresholds as ct
from src.evaluation import queue as qu
from src.evaluation.capacity import fixed_k_metrics
from src.evaluation.evidence_labels import (
    ASSUMED_SCENARIO_INPUT, HYPOTHETICAL_DISCLOSURE, MODEL_GENERATED, OBSERVED_DATASET, SIMULATED_OUTCOME,
    labelled, require_disclosed,
)
from src.models import phase5_grid as grid
from src.models import phase5b2_experiments as px
from src.models import phase5b4_replay as rp
from src.models.phase4_continuity import score_diagnostics
from src.models.phase5_settings import OTHER_BOOTSTRAP_SEED, WINDOW_1_END_TIME, pre_registered_configuration
from src.models.run_phase5b2_grid import compute_grid
from src.reproducibility.dataset import verify_dataset
from src.reproducibility.manifest import (
    canonical_sha256, dumps_strict, git_state, installed_version, write_result_json,
)

DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "phase5b4_results.json"
GRID_RESULTS = PROJECT_ROOT / "reports" / "phase5b2_grid_results.json"
PHASE5B3_RESULTS = PROJECT_ROOT / "reports" / "phase5b3_results.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RUNTIME_KEY = "runtime_seconds"
FAMILY_LABEL = {grid.LR: "LR", grid.HGB: "HGB"}
ORACLE = "oracle_labels_as_scores"
BUCKET_OFFSETS_MINUTES = (0, 15, 30, 45)
#: SLA lengths flagged as weakly identified on validation (Section 9.3, feasibility limits).
WEAKLY_IDENTIFIED_SLA_HOURS = (4,)
#: Top-level result sections that must carry an evidence class.
EVIDENCE_SECTIONS = ("data", "test_isolation", "score_cache_verification", "champion_record",
                     "calibrators", "step5_scenario_inputs", "step5_time_based_queue",
                     "step5_bucketed_top_k", "step5_recall_gap_vs_fixed_k", "step5_per_r_thresholds")


REPLAY_KEY = "temporal_transfer_diagnostic"
REPLAY_HEADING = "temporal-transfer diagnostic (does not affect the champion)"
REPLAY_REPLICATES = 2_000


class HardStop(RuntimeError):
    """A pre-registered stop condition: report it, never work around it."""


def _normalized(obj):
    return json.loads(dumps_strict(obj))


# ---------------------------------------------------------------------------
# Continuity checks (hard stops)
# ---------------------------------------------------------------------------

def verify_score_cache(run: dict, config: DatasetConfig, recorded_grid: dict) -> dict:
    """Every recorded per-configuration score summary must be reproduced **exactly** (28 configs).

    Score vectors are never stored on disk (storage policy), so the recorded
    fingerprint is compared: validation and per-window AP, ROC-AUC and fixed-K
    rows (with tie reports), and the label-free score diagnostics of the
    validation and ``T_cal`` scores. Any difference is a hard stop.
    """
    settings = pre_registered_configuration()["operations"]
    validation = run["validation"]
    y = validation[config.target_column].to_numpy()
    times, positions = validation[config.time_column].to_numpy(), validation.index.to_numpy()
    window_labels = split_two_time_windows(validation[config.time_column]).labels.astype(str).to_numpy()
    mismatches = []
    for cid, f in run["fitted"].items():
        recorded = recorded_grid["configurations"].get(cid)
        if recorded is None:
            mismatches.append(f"{cid}: not in the recorded grid")
            continue
        track = px.evaluate_track(f["scores"]["validation"]["decision_function"], y, times, positions,
                                  window_labels, settings["fixed_k"], settings["fixed_k_windows"],
                                  config.positive_label)
        expected = recorded["tracks"]["track_b_primary"]
        for key in ("validation", "windows", "score_diagnostics"):
            if _normalized(track[key]) != expected[key]:
                mismatches.append(f"{cid}: validation {key}")
        if _normalized(score_diagnostics(f["scores"]["t_cal"]["decision_function"])) != \
                recorded["t_cal_scores"]["decision_function"]:
            mismatches.append(f"{cid}: T_cal score diagnostics")
    if set(recorded_grid["configurations"]) != set(run["fitted"]):
        mismatches.append("configuration sets differ")
    if mismatches:
        raise HardStop("Score recompute mismatch against reports/phase5b2_grid_results.json: "
                       + "; ".join(mismatches))
    return {"file": "reports/phase5b2_grid_results.json", "n_configurations": len(run["fitted"]),
            "compared": ["validation AP, ROC-AUC, fixed-K rows and tie reports", "W1 and W2 AP, ROC-AUC, "
                         "scaled fixed-K rows", "validation score diagnostics (n unique, ties, min, max)",
                         "T_cal score diagnostics"],
            "comparison": "exact equality after strict-JSON normalization (no tolerance)",
            "all_identical": True}


def champion_record(phase5b3: dict) -> dict:
    """The recorded step-7 champion, quoted read-only. Nothing in 5B-4 writes or recomputes it."""
    decision = phase5b3["champion_decision"]
    record = {k: decision[k] for k in ("champion", "challenger", "champion_config_id", "challenger_config_id",
                                       "e1_passed", "e2_passed", "rule", "statement")}
    if (record["champion_config_id"], record["challenger_config_id"]) != ("LR-10", "HGB-14"):
        raise HardStop(f"Unexpected recorded champion {record['champion_config_id']}; 5B-4 assumes LR-10.")
    return {**record, "source": "reports/phase5b3_results.json (quoted; never rewritten)",
            "status": "decided at protocol step 7 by E1 + E2 only; 5B-4 cannot change it"}


def fit_calibrators(run: dict, config: DatasetConfig, config_ids) -> dict:
    """Primary Platt calibrator of each configuration, fitted on ``T_cal`` scores and labels only."""
    y_cal = (run["cal_rows"][config.target_column] == config.positive_label).to_numpy()
    return {cid: cal.primary_calibrator(run["fitted"][cid]["scores"]["t_cal"]["decision_function"], y_cal, True)
            for cid in config_ids}


def verify_calibrators(calibrators: dict, phase5b3: dict, selected: dict) -> dict:
    """The selected pair's calibrators must equal the 5B-3 record exactly (hard stop)."""
    out = {}
    for fam, cid in selected.items():
        recorded = phase5b3["calibration"]["calibrators"][FAMILY_LABEL[fam]]["sigmoid_c_a"]
        now = calibrators[cid]
        same = (now["A"], now["B"], now["calibrated"]) == (recorded["A"], recorded["B"], recorded["calibrated"])
        if not same:
            raise HardStop(f"{cid}: the T_cal calibrator differs from reports/phase5b3_results.json.")
        out[cid] = {"A": now["A"], "B": now["B"], "identical_to_phase5b3": True}
    return out


# ---------------------------------------------------------------------------
# Part A: protocol step 5 on full validation
# ---------------------------------------------------------------------------

def step5_operational(positive, scores: dict, times, positions, amounts, calibrators: dict,
                      start_time: int, end_time: int) -> dict:
    """Queue, bucketed top-k, recall gap and per-R thresholds for each named score vector."""
    operations = pre_registered_configuration()["operations"]
    capacities, slas, r_grid = operations["queue_capacity_per_hour"], operations["sla_hours"], \
        operations["review_cost_ratio_R"]
    y = np.asarray(positive, dtype=bool)
    duration_hours = (end_time - start_time + 1) / 3600.0
    vectors = {**scores, ORACLE: qu.oracle_scores(y)}

    queue_rows = []
    for c in capacities:
        for s in slas:
            row = {"queue_capacity_per_hour": c, "sla_hours": s,
                   "slot_seconds": qu.slot_seconds(c),
                   "weakly_identified": s in WEAKLY_IDENTIFIED_SLA_HOURS,
                   "by_model": {name: qu.run_queue(v, times, positions, y, c, s, start_time, end_time, amounts)
                                for name, v in vectors.items()}}
            queue_rows.append(row)

    bucket_rows = []
    for c in capacities:
        for s in slas:
            per_offset = {}
            for minutes in BUCKET_OFFSETS_MINUTES:
                per_offset[str(minutes)] = {
                    name: qu.bucketed_metrics(qu.bucketed_top_k(v, times, positions, c, int(s * 3600), start_time,
                                                                end_time, minutes * 60), y)
                    for name, v in vectors.items()}
            recall_range = {name: [min(per_offset[o][name]["recall"] for o in per_offset),
                                   max(per_offset[o][name]["recall"] for o in per_offset)] for name in vectors}
            online = next(r for r in queue_rows if r["queue_capacity_per_hour"] == c and r["sla_hours"] == s)
            bucket_rows.append({"queue_capacity_per_hour": c, "sla_hours": s, "by_offset_minutes": per_offset,
                                "recall_range_over_offsets": recall_range,
                                "online_queue_recall": {n: online["by_model"][n]["recall_within_sla"]
                                                        for n in vectors}})

    gap_rows = []
    for row in queue_rows:
        budget = row["by_model"][ORACLE]["n_slots"]
        entry = {"queue_capacity_per_hour": row["queue_capacity_per_hour"], "sla_hours": row["sla_hours"],
                 "matched_budget_k": budget, "by_model": {}}
        for name, v in vectors.items():
            fk = fixed_k_metrics(y, v, times, positions, budget)
            queue_recall = row["by_model"][name]["recall_within_sla"]
            entry["by_model"][name] = {"fixed_k_tp": fk["tp"], "fixed_k_recall": fk["recall_at_k"],
                                       "fixed_k_tie_sensitive": fk["ties"]["tie_sensitive"],
                                       "queue_tp": row["by_model"][name]["tp"], "queue_recall": queue_recall,
                                       "recall_gap_fixed_k_minus_queue": fk["recall_at_k"] - queue_recall}
        gap_rows.append(entry)

    thresholds = {}
    for name, v in scores.items():
        calibrator = calibrators.get(name)
        thresholds[name] = {
            "review_cost": ct.per_r_thresholds(y, v, calibrator, r_grid, duration_hours, ct.PRIMARY),
            "appendix_classical_fp_fn": ct.per_r_thresholds(y, v, calibrator, r_grid, duration_hours,
                                                            ct.CLASSICAL),
        }
    return {"queue": queue_rows, "bucketed": bucket_rows, "recall_gap": gap_rows, "thresholds": thresholds,
            "duration_hours": duration_hours, "period": [int(start_time), int(end_time)]}


def part_a_sections(step5: dict, n_rows: int, n_frauds: int, selected_names: dict) -> dict:
    """Wrap the step-5 outputs in labelled result sections."""
    operations = pre_registered_configuration()["operations"]
    scope = (f"validation (development), {n_rows:,} rows, {n_frauds} frauds, period Time "
             f"{step5['period'][0]:,}-{step5['period'][1]:,} ({step5['duration_hours']:.3f} h)")
    common = {"partition": scope, "models": selected_names,
              "role": "development result and input to the later freeze manifest; never a champion input"}
    return {
        "step5_scenario_inputs": labelled(ASSUMED_SCENARIO_INPUT, {
            "queue_capacity_per_hour": operations["queue_capacity_per_hour"],
            "sla_hours": operations["sla_hours"],
            "review_cost_ratio_R": operations["review_cost_ratio_R"],
            "bucket_offsets_minutes": list(BUCKET_OFFSETS_MINUTES),
            "source": "frozen grids of protocol Sections 8.2 and 9.3 [H] (src/models/phase5_settings.py); unchanged",
            "assumptions": ["capacities, SLAs and R are assumed, not observed",
                            "one review = 1 cost unit for every alert; a missed fraud costs R units",
                            "a review, when performed, prevents the whole loss"]}),
        "step5_time_based_queue": labelled(SIMULATED_OUTCOME, {
            **common,
            "definition": "protocol Section 9.3 event ordering (R4-04): first slot t0 + delta; inclusive SLA "
                          "boundary; expiry before selection; idle slots lost; expired vs censored at "
                          "tau_last + delta; censored counted as not caught; drain as a sensitivity",
            "oracle": "labels as scores, same simulation; a label-based reference ceiling, not a model",
            "peak_backlog": "max over slots of eligible unreviewed rows (and frauds) after expiry, before selection",
            "delay_percentile": "numpy linear-interpolation 90th percentile of review time - arrival",
            "sla_4h_note": "SLA 4 h is weakly identified on validation (5.11 h period; Section 9.3)",
            "scenarios": step5["queue"]}),
        "step5_bucketed_top_k": labelled(SIMULATED_OUTCOME, {
            **common,
            "definition": "protocol Section 9.4; buckets [t0 + o + j*S) clipped to the period, half-open; partial "
                          "buckets get floor(c * length / 3600) reviews (convention fixed in 5B-4)",
            "scenarios": step5["bucketed"]}),
        "step5_recall_gap_vs_fixed_k": labelled(SIMULATED_OUTCOME, {
            **common,
            "definition": "Section 9.5: recall@K (fixed-K, retrospective) minus the online-queue recall within "
                          "SLA, with K = the queue's number of review slots (identical review budget)",
            "scenarios": step5["recall_gap"]}),
        "step5_per_r_thresholds": labelled(SIMULATED_OUTCOME, {
            **common,
            "rules": {"bayes": "p* = 1/R on calibrated p (T_cal sigmoid; z >= logit(1/R)); derived, uses no "
                               "validation labels",
                      "empirical": "owner decision D3: candidates = unique validation scores + review none; "
                                   "score >= t; cost ties to the higher threshold; decision_function scale",
                      "break_even": "alerts / TP = 1 / precision (classical: FP / TP)",
                      "classical_appendix": "cost = FP + R * FN; Bayes threshold 1 / (1 + R)"},
            "in_sample_warning": "the empirical thresholds are chosen on these validation rows; their costs are "
                                 "optimistic in-sample values",
            "by_model": step5["thresholds"]}),
    }


def run_part_a(run: dict, config: DatasetConfig, recorded_grid: dict, phase5b3: dict) -> tuple[dict, dict]:
    """Continuity checks, then the step-5 analyses. Returns (sections, context for part B)."""
    timings: dict[str, float] = {}
    clock = time.perf_counter()
    verification = verify_score_cache(run, config, recorded_grid)
    timings["score_cache_verification"] = time.perf_counter() - clock
    champion = champion_record(phase5b3)
    selected = {grid.LR: champion["champion_config_id"] if champion["champion"] == grid.LR
                else champion["challenger_config_id"],
                grid.HGB: champion["challenger_config_id"] if champion["champion"] == grid.LR
                else champion["champion_config_id"]}
    clock = time.perf_counter()
    calibrators = fit_calibrators(run, config, list(run["fitted"]))
    calibrator_check = verify_calibrators(calibrators, phase5b3, selected)
    timings["calibrators_28"] = time.perf_counter() - clock

    validation = run["validation"]
    y = (validation[config.target_column] == config.positive_label).to_numpy()
    times, positions = validation[config.time_column].to_numpy(), validation.index.to_numpy()
    amounts = validation["Amount"].to_numpy()
    names = {fam: selected[fam] for fam in grid.FAMILIES}
    scores = {names[fam]: run["fitted"][names[fam]]["scores"]["validation"]["decision_function"]
              for fam in grid.FAMILIES}
    usable = {cid: calibrators[cid] for cid in scores if calibrators[cid]["calibrated"]}
    clock = time.perf_counter()
    t0, t1 = int(times.min()), int(times.max())
    step5 = step5_operational(y, scores, times, positions, amounts, usable, t0, t1)
    timings["step5_operational"] = time.perf_counter() - clock

    sections = {
        "data": labelled(OBSERVED_DATASET, {
            "t_cal": {"n_rows": int(len(run["cal_rows"])),
                      "n_positive": int((run["cal_rows"][config.target_column] == config.positive_label).sum())},
            "validation": {"n_rows": int(len(validation)), "n_positive": int(y.sum()),
                           "time_range": [t0, t1], "duration_hours": step5["duration_hours"]}}),
        "test_isolation": labelled(OBSERVED_DATASET, {
            "test_rows_removed_before_label_access": run["n_test_removed"],
            "max_time_in_processed_rows": run["max_time"],
            "statement": "Test rows were removed by Time alone before any label was read. No test row reached "
                         "any fit, score, calibrator, threshold, queue or replay in this run."}),
        "score_cache_verification": labelled(MODEL_GENERATED, verification),
        "champion_record": labelled(MODEL_GENERATED, champion),
        "calibrators": labelled(MODEL_GENERATED, {
            "method": "sigmoid (Platt) on decision_function scores, fitted on T_cal only (own fitter, 5B-3)",
            "selected_pair_check": calibrator_check,
            "all_28": {cid: {k: c[k] for k in ("calibrated", "classification", "A", "B", "converged")}
                       for cid, c in calibrators.items()},
            "note": "all 28 are fitted once so that any W1-selected configuration has its own calibrator (part B)"}),
        **part_a_sections(step5, int(len(validation)), int(y.sum()),
                          {FAMILY_LABEL[f]: names[f] for f in grid.FAMILIES}),
    }
    context = {"selected": selected, "calibrators": calibrators, "step5": step5, "champion": champion}
    return sections, {"context": context, "timings": timings}


# ---------------------------------------------------------------------------
# Part B: W1 -> W2 decision replay (protocol step 8; a diagnostic only)
# ---------------------------------------------------------------------------

def build_windows(run: dict, config: DatasetConfig,
                  expected_w1_end: int | None = WINDOW_1_END_TIME) -> tuple[rp.Window, rp.Window]:
    """W1 / W2 from the unchanged ``split_two_time_windows``; the boundary must be the frozen 142,280.

    ``expected_w1_end=None`` skips the boundary check (synthetic tests only).
    """
    validation = run["validation"]
    split = split_two_time_windows(validation[config.time_column])
    labels = split.labels.astype(str).to_numpy()
    times = validation[config.time_column].to_numpy()
    if expected_w1_end is not None and split.window_1_end_time != expected_w1_end:
        raise HardStop(f"W1 ends at {split.window_1_end_time}, not at the frozen {expected_w1_end}.")
    y = (validation[config.target_column] == config.positive_label).to_numpy()
    windows = []
    for name, start, end in (("window_1", int(times.min()), int(split.window_1_end_time)),
                             ("window_2", int(split.window_2_start_time), int(times.max()))):
        m = labels == name
        windows.append(rp.Window(
            name=name, positive=y[m], times=times[m], positions=validation.index.to_numpy()[m],
            amounts=validation["Amount"].to_numpy()[m],
            scores={cid: f["scores"]["validation"]["decision_function"][m] for cid, f in run["fitted"].items()},
            start=start, end=end))
    return windows[0], windows[1]


def w2_label_flip_check(run, config, calibrators, configurations, r_grid, ks, n_replicates, expected_w1_end,
                        frozen: dict) -> dict:
    """Section 10.2 / 12.1: flipping every W2 label must leave every frozen W1 decision unchanged (hard stop)."""
    validation = run["validation"].copy()
    w2_rows = validation[config.time_column].to_numpy() > int(split_two_time_windows(
        validation[config.time_column]).window_1_end_time)
    target = config.target_column
    flipped_labels = np.where(validation[target].to_numpy() == config.positive_label, 0, config.positive_label)
    validation.loc[w2_rows, target] = flipped_labels[w2_rows]
    w1_flipped, _ = build_windows({**run, "validation": validation}, config, expected_w1_end)
    decisions = rp.w1_decisions(w1_flipped, configurations, calibrators, r_grid, ks)
    champion = rp.replay_champion(w1_flipped, decisions, n_replicates, OTHER_BOOTSTRAP_SEED)
    same = (_normalized(decisions) == _normalized(frozen["decisions"])
            and _normalized(champion) == _normalized(frozen["replay_champion"]))
    if not same:
        raise HardStop("W2 label-flip test failed: a frozen W1 decision changed when W2 labels were flipped.")
    return {"w2_rows_flipped": int(w2_rows.sum()), "frozen_w1_decisions_unchanged": True,
            "replay_champion_unchanged": True}


def run_replay(run: dict, config: DatasetConfig, calibrators: dict, champion: dict,
               n_replicates: int = REPLAY_REPLICATES,
               expected_w1_end: int | None = WINDOW_1_END_TIME) -> tuple[dict, dict]:
    """The replay section (Section 10). It reads the recorded champion only to report agreement."""
    operations = pre_registered_configuration()["operations"]
    r_grid, ks = operations["review_cost_ratio_R"], operations["fixed_k_windows"]
    capacities = operations["queue_capacity_per_hour"]
    slas = [s for s in operations["sla_hours"] if s <= rp.REPLAY_SLA_HOURS_MAX]
    configurations = [{k: f[k] for k in ("config_id", "family", "params")} for f in run["fitted"].values()]
    timings: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name):
        nonlocal clock
        now = time.perf_counter()
        timings[name], clock = now - clock, now

    w1, w2 = build_windows(run, config, expected_w1_end)
    decisions = rp.w1_decisions(w1, configurations, calibrators, r_grid, ks)
    replay_champion = rp.replay_champion(w1, decisions, n_replicates, OTHER_BOOTSTRAP_SEED)
    lap("w1_decisions_and_replay_champion")
    flip_check = w2_label_flip_check(run, config, calibrators, configurations, r_grid, ks, n_replicates,
                                     expected_w1_end, {"decisions": decisions, "replay_champion": replay_champion})
    lap("w2_label_flip_check")
    measured = rp.measure(decisions, w1, w2, configurations, r_grid)
    lap("q1_q2_measurement")
    q3 = {fam: rp.procedure_bootstrap(fam, configurations, w1, w2, calibrators, r_grid, ks, n_replicates,
                                      OTHER_BOOTSTRAP_SEED) for fam in grid.FAMILIES}
    lap("q3_procedure_bootstrap")
    q3_blocks = {fam: rp.procedure_bootstrap(fam, configurations, w1, w2, calibrators, r_grid, ks, n_replicates,
                                             OTHER_BOOTSTRAP_SEED, scheme="block_10min") for fam in grid.FAMILIES}
    lap("q3_block_10min_sensitivity")
    queue = {}
    for fam in grid.FAMILIES:
        cid = decisions[fam]["selected_config_id"]
        queue[FAMILY_LABEL[fam]] = {"config_id": cid, "scenarios": [
            rp.queue_with_ranges(w2, w2.scores[cid], c, s) for c in capacities for s in slas]}
    oracle = qu.oracle_scores(w2.positive)
    queue["oracle_labels_as_scores"] = {"scenarios": [
        {"queue_capacity_per_hour": c, "sla_hours": s,
         "point": qu.run_queue(oracle, w2.times, w2.positions, w2.positive, c, s, w2.start, w2.end, w2.amounts)}
        for c in capacities for s in slas]}
    lap("w2_queue_with_ranges")

    per_family = {}
    for fam in grid.FAMILIES:
        label, d, m, b, bb10 = FAMILY_LABEL[fam], decisions[fam], measured[fam], q3[fam], q3_blocks[fam]
        hyper = m["hyperparameters"]
        cost_rows = []
        for row, q3_row, q3b_row in zip(m["empirical_cost_thresholds"], b["by_R"], bb10["by_R"]):
            cost_rows.append({
                "R": row["R"],
                "q1_w2": row["q1_w2"],
                "q3_range_stratified_iid": {k: q3_row[k] for k in ("cost_per_hour", "cost_threshold_alerts",
                                                                    "cost_threshold_precision",
                                                                    "cost_threshold_recall")},
                "q3_sensitivity_block_10min": {"cost_per_hour": q3b_row["cost_per_hour"]},
                "w1_in_sample_optimistic": row["w1_in_sample"],
                "retrospective_oracle_not_deployable": {
                    **row["q2_retrospective_oracle_not_deployable"],
                    "cost_regret_per_hour": row["cost_regret_per_hour"],
                    "regret_materiality": rp.materiality(row["cost_regret_per_hour"], q3_row["cost_regret_per_hour"])},
                "threshold_decision_function_frozen_on_w1": row["threshold_decision_function"],
                "no_review_cost_per_hour_w2": row["no_review_cost_per_hour_w2"]})
        bayes = m["bayes_thresholds"]
        if isinstance(bayes, list):
            bayes = [{**row, "q3_range_stratified_iid": {k: q3_row[k] for k in (
                "bayes_cost_per_hour", "bayes_alerts", "bayes_precision", "bayes_recall") if k in q3_row}}
                     for row, q3_row in zip(bayes, b["by_R"])]
        k_rows = [{**row, "q3_range_stratified_iid": q3_k, "w1_ties_at_threshold": d_k["w1_ties_at_threshold"]}
                  for row, q3_k, d_k in zip(m["k_equivalent_thresholds"], b["by_k"], d["k_equivalent_thresholds"])]
        per_family[label] = {
            "w1_selected_config_id": d["selected_config_id"],
            "hyperparameters_and_ap": labelled(MODEL_GENERATED, {
                "q1_average_precision_w2": hyper["q1_average_precision_w2"],
                "q3_range_stratified_iid": b["ap"],
                "q3_sensitivity_block_10min": bb10["ap"],
                "w1_in_sample_average_precision_optimistic":
                    m["ranking_w1_vs_w2"]["w1"]["average_precision_in_sample_optimistic"],
                "retrospective_oracle_not_deployable": {
                    **hyper["q2_retrospective_oracle_not_deployable"],
                    "regret_q2_minus_q1": hyper["regret_q2_minus_q1"],
                    "regret_materiality": rp.materiality(hyper["regret_q2_minus_q1"], b["ap_regret"])},
                "w1_selection": d["selection"],
                "q3_selection_frequency": b["selection_frequency"],
                "q3_sensitivity_selection_frequency": bb10["selection_frequency"],
                "w2_ap_grid_spread": hyper["w2_ap_grid_spread"],
                "w1_average_precision_by_config": d["w1_average_precision_by_config"],
                "w2_average_precision_by_config": hyper["w2_average_precision_by_config"]}),
            "ranking_w1_vs_w2": labelled(MODEL_GENERATED, m["ranking_w1_vs_w2"]),
            "k_equivalent_thresholds": labelled(MODEL_GENERATED, {
                "rule": "t = score of the K-th ranked W1 row (Section 9.2 key, scaled K); on W2 alerts = score >= t; "
                        "the realized W2 alert count may differ from K by design",
                "rows": k_rows}),
            "empirical_cost_thresholds": labelled(SIMULATED_OUTCOME, {
                "rule": "owner decision D3 on W1: unique W1 scores + review none, score >= t, cost ties to the "
                        "higher threshold; frozen and applied to W2",
                "rows": cost_rows}),
            "bayes_thresholds": labelled(SIMULATED_OUTCOME, {
                "rule": "p* = 1/R on the selected configuration's T_cal calibrator (derived; uses no labels)",
                "rows": bayes}),
            "calibration_transfer": labelled(MODEL_GENERATED, {"summary": m["calibration_transfer"]}),
            "q3_procedure_bootstrap_detail": labelled(SIMULATED_OUTCOME, {
                "stratified_iid": {k: v for k, v in b.items()},
                "block_10min_sensitivity": {k: v for k, v in bb10.items()}}),
        }

    rec_family = champion["champion"]
    agreement = {
        "full_validation_champion": {"family": rec_family, "config_id": champion["champion_config_id"],
                                     "source": "champion_record (Phase 5B-3, step 7)"},
        "replay_champion": {"family": replay_champion["replay_champion_family"],
                            "config_id": replay_champion["replay_champion_config_id"]},
        "same_family": replay_champion["replay_champion_family"] == rec_family,
        "same_config": replay_champion["replay_champion_config_id"] == champion["champion_config_id"],
        "w1_selected_pair_delta_ap_w2_hgb_minus_lr": (
            measured[grid.HGB]["hyperparameters"]["q1_average_precision_w2"]
            - measured[grid.LR]["hyperparameters"]["q1_average_precision_w2"]),
        "note": "descriptive only; it never feeds back into the champion decision"}

    replay = labelled(MODEL_GENERATED, {
        "heading": REPLAY_HEADING,
        "statements": [
            "This replay checks the W1-trained decision procedure, NOT the full-validation champion: the champion "
            "(LR-10) was selected with all validation rows, so only test can evaluate it independently.",
            "The difference between W1 in-sample values and Q1 mixes selection optimism, the prevalence shift "
            f"({w1.positive.mean():.3%} in W1 -> {w2.positive.mean():.3%} in W2) and genuine drift; one transfer "
            "cannot separate them.",
            f"Scope: W2 is {w2.hours:.2f} h within one afternoon; a good transfer shows stability over ~2.5 h, not "
            "long-term robustness.",
            "Q2 is a retrospective oracle chosen with W2 labels: not deployable and never a model's performance.",
            "Regret is >= 0 by construction; it is called material only outside the 95% band of per-replicate "
            "regrets.",
            "Nothing here was refitted: the 28 cached score vectors and the 28 T_cal calibrators are reused."],
        "owner_decisions": {
            "D2": "documented interpretation of Section 10.3 (not a design change): Q3 separately per family; "
                  "B = 2,000 stratified i.i.d. resamples of W1 and W2 independently, fresh default_rng(0) per "
                  "analysis; hyperparameters and thresholds re-selected on each W1 resample and measured on the W2 "
                  "resample; replay champion computed once outside Q3 (B = 2,000); queue on W2 = point estimates "
                  "with leave-one-15-min-block-out and leave-one-burst-out ranges (burst = frauds with gaps <= "
                  "300 s); 10-min block sensitivity (16 units) for AP and cost only",
            "D3": "empirical cost thresholds: unique scores + review none, inclusive >=, cost ties to the higher "
                  "threshold (also used in part A)"},
        "q3_rng_note": "both families' analyses start from default_rng(0) and the windows have equal sizes across "
                       "families, so they draw identical resamples (paired); no cross-analysis independence is "
                       "claimed (Addendum C3)",
        "windows": {w.name: {"time": [w.start, w.end], "hours": w.hours, "n_rows": int(len(w.positive)),
                             "n_positive": int(w.positive.sum()), "prevalence": float(w.positive.mean())}
                    for w in (w1, w2)},
        "safeguards": {"w2_label_flip": flip_check},
        "frozen_w1_decisions": labelled(SIMULATED_OUTCOME, {
            "note": "every decision below was made on W1 arrays only and frozen before W2 was read; the "
                    "R-dependent thresholds use assumed R [H]",
            "review_cost_ratio_R": [float(r) for r in r_grid],
            "by_family": {FAMILY_LABEL[f]: decisions[f] for f in grid.FAMILIES}}),
        "replay_champion": replay_champion,
        "champion_agreement": agreement,
        "by_family": per_family,
        "queue_w2": labelled(SIMULATED_OUTCOME, {
            "scope": "W2 only, SLA <= 2 h (4 h excluded: never binding in a 2.5-hour window); capacities and SLAs "
                     "are assumed [H]; ranges are leave-one-out ranges, not confidence intervals; period fixed "
                     "when rows are left out",
            "queue_capacity_per_hour": capacities, "sla_hours": slas, "by_model": queue}),
    })
    return replay, timings


def assemble_results(sections: dict, replay: dict) -> dict:
    """Champion and replay sit under separate keys; the champion block is copied from part A unchanged."""
    out = dict(sections)
    out[REPLAY_KEY] = replay
    return out


def make_figures(sections: dict, figures_dir: Path) -> list[dict]:
    from src.visualization.phase5b4_figures import cost_per_hour_figure, queue_recall_figure
    import matplotlib.pyplot as plt
    out = []
    queue = sections["step5_time_based_queue"]
    path = Path(figures_dir) / "phase5b4_queue_recall.png"
    fig = queue_recall_figure(queue["scenarios"], queue["partition"], path)
    plt.close(fig)
    out.append({"file": f"reports/figures/{path.name}", "evidence_class": SIMULATED_OUTCOME, "hypothetical": True,
                "disclosure": HYPOTHETICAL_DISCLOSURE,
                "content": "online-queue recall within SLA vs assumed capacity, per assumed SLA (validation)"})
    thresholds = sections["step5_per_r_thresholds"]
    path = Path(figures_dir) / "phase5b4_cost_per_hour.png"
    fig = cost_per_hour_figure(thresholds["by_model"], thresholds["partition"], path)
    plt.close(fig)
    out.append({"file": f"reports/figures/{path.name}", "evidence_class": SIMULATED_OUTCOME, "hypothetical": True,
                "disclosure": HYPOTHETICAL_DISCLOSURE,
                "content": "cost per hour vs assumed R at the Bayes and empirical thresholds (validation)"})
    return out


def provenance(dataset: dict) -> dict:
    settings = pre_registered_configuration()
    return {"dataset": dataset, "git": git_state(),
            "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                            "scikit_learn": sklearn.__version__, "scipy": installed_version("scipy"),
                            "matplotlib": matplotlib.__version__},
            "seeds": settings["seeds"],
            "pre_registered_configuration_sha256": canonical_sha256(settings)}


def check_environment() -> None:
    if np.__version__ != "2.3.2":
        raise HardStop(f"NumPy {np.__version__} found; seeded draws are verified only for NumPy 2.3.2.")


def run(config: DatasetConfig = CREDITCARD, figures_dir: Path | None = FIGURES_DIR) -> dict:
    check_environment()
    dataset = verify_dataset(config.path)
    if dataset["status"] != "ok":
        raise HardStop(f"Dataset SHA-256 check failed: {dataset['status']} ({dataset['path']}).")
    df = pd.read_csv(config.path)
    start = time.perf_counter()
    grid_run = compute_grid(df, config, check_hgb_determinism=False)
    grid_seconds = time.perf_counter() - start
    recorded_grid = json.loads(GRID_RESULTS.read_text())
    phase5b3 = json.loads(PHASE5B3_RESULTS.read_text())
    sections, extra = run_part_a(grid_run, config, recorded_grid, phase5b3)
    champion_before = copy.deepcopy(sections["champion_record"])
    replay, replay_timings = run_replay(grid_run, config, extra["context"]["calibrators"], sections["champion_record"])
    results = assemble_results(sections, replay)
    if results["champion_record"] != champion_before or champion_record(phase5b3) != {
            k: v for k, v in champion_before.items() if k != "evidence_class"}:
        raise HardStop("Champion isolation failed: the recorded champion changed during the replay.")
    require_disclosed(results, EVIDENCE_SECTIONS + (REPLAY_KEY,))
    figures = make_figures(results, figures_dir) if figures_dir is not None else []
    return {
        "phase": "5B-4: completion of protocol step 5 on full validation (part A, deferred in 5B-3, D3) and the "
                 "W1 -> W2 decision replay of step 8 (part B)",
        "result_type": "development (validation); no test evaluation; champion unchanged",
        "scope": {"champion": "quoted read-only from Phase 5B-3; no 5B-4 output can change it",
                  "replay": f"key '{REPLAY_KEY}': {REPLAY_HEADING}",
                  "decisions": {
                      "D2": "Q3 separately per family (documented interpretation of Section 10.3; owner, 2026-12-01)",
                      "D3": "empirical cost thresholds = unique scores + review none, inclusive >=, cost ties to "
                            "the higher threshold (owner, 2026-12-01)"},
                  "not_started": "5B-5 (freeze manifest, test evaluation) and 5C"},
        "evidence_classes": {
            "observed_dataset": "read from the dataset", "model_generated": "computed from fitted models and data",
            "assumed_scenario_input": "assumed operational parameter (hypothetical)",
            "simulated_outcome": "computed from model results and assumed inputs (hypothetical)"},
        "provenance": provenance(dataset),
        **results,
        "figures": figures,
        RUNTIME_KEY: {"grid_recompute": grid_seconds, **extra["timings"], **replay_timings},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5B-4: step-5 completion and the W1 -> W2 replay.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    try:
        output = run(figures_dir=args.figures_dir)
    except HardStop as stop:
        print(f"HARD STOP: {stop}", file=sys.stderr)
        return 2
    record = write_result_json(output, args.output)
    print(f"wrote {record['path']} ({record['bytes']} bytes, {record['status']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
