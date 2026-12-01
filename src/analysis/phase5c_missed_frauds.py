"""Post-hoc, exploratory analysis of the test frauds missed by both frozen models (Phase 5C).

**Label: post-hoc, exploratory, after test results were seen.** The owner and
mentor allowed this analysis (Phase 5C plan, decisions P1-P4, 2026-12-01) as a
description of the final test result. It never feeds back into any model,
threshold, champion, headline or frozen file, and nothing in ``src/models``
imports it. Ideas it suggests go to a "future work" list only.

Test scores were never stored, so they are recomputed with the frozen pipeline
**without any change**, and a verification gate runs before any test label is
read. The analysis stops on any mismatch:

1. refit LR-10 and HGB-14 on ``T_fit``; refit gate D8 (validation and ``T_cal``
   summaries, calibrators);
2. score the test features and rebuild the label-free stage; it must equal the
   committed ``reports/phase5b5_label_free_stage.json`` exactly (score
   summaries, test K edges and every alert / reviewed-set hash);
3. only then are the labels released, and AP and TP@K of both models must
   reproduce ``reports/phase5_final_test_results.json`` exactly.

The run lock, the freeze manifest and the final results file are only read:
their SHA-256 is checked before and after, and the output is a separate file.

Definitions (decision P1): a fraud is **missed by both** at K if its rank under
the Section 9.2 key is greater than K for both models. Primary K = 500 (never
caught at any frozen K), secondary K = 100. Validation frauds use the same
definitions on the refitted validation scores (development data).

Usage, from the repository root::

    python -m src.analysis.phase5c_missed_frauds
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.config import CREDITCARD, PROJECT_ROOT, DatasetConfig
from src.data.split import TEST, assign_partitions
from src.evaluation import block_bootstrap as bb
from src.evaluation.evidence_labels import MODEL_GENERATED, OBSERVED_DATASET, labelled
from src.models import phase5_grid as grid
from src.models import phase5b4_replay as rp
from src.models import run_phase5b5_test as r5
from src.models.phase5b5_plan import (
    FINAL_RESULTS_PATH, LABEL_FREE_STAGE_PATH, MANIFEST_PATH, PINNED_DEVELOPMENT_FILES, RUN_LOCK_PATH,
)
from src.models.ranking_score import calibrated_logits, ranking_order, ranking_scores
from src.reproducibility.dataset import sha256_file, verify_dataset
from src.reproducibility.manifest import write_result_json

POSTHOC_LABEL = "post-hoc, exploratory, after test results were seen"
OUTPUT_PATH = "reports/phase5c_posthoc_missed_frauds.json"
PRIMARY_K, SECONDARY_K = 500, 100
BURST_HOUR = 42  # elapsed hour holding 18 of the 52 test frauds (Phase 3 [D])
PROTECTED_FILES = (RUN_LOCK_PATH, MANIFEST_PATH, FINAL_RESULTS_PATH, LABEL_FREE_STAGE_PATH)


class VerificationStop(RuntimeError):
    """The recomputation does not reproduce the frozen test run exactly; no label is read."""


class HeldLabels:
    """Test labels held back until the verification gate has passed."""

    def __init__(self, values):
        self._values = np.asarray(values, dtype=bool).copy()
        self._released = False

    def release(self, gate: dict) -> np.ndarray:
        if not gate.get("passed"):
            raise VerificationStop("Labels requested before the verification gate passed.")
        self._released = True
        return self._values.copy()

    @property
    def released(self) -> bool:
        return self._released


def ranks(scores, times, positions) -> np.ndarray:
    """1-based rank of every row under the Section 9.2 key (score desc, Time asc, position asc)."""
    order = ranking_order(scores, times, positions)
    out = np.empty(len(order), dtype=np.int64)
    out[order] = np.arange(1, len(order) + 1)
    return out


def burst_index(times, positive) -> tuple[np.ndarray, list[int]]:
    """Burst id per row (-1 for non-frauds) with the approved 5B-4 definition (gaps <= 300 s)."""
    ids = np.full(len(positive), -1, dtype=np.int64)
    bursts = rp.fraud_bursts(times, positive)
    for b, rows in enumerate(bursts):
        ids[rows] = b
    return ids, [int(len(rows)) for rows in bursts]


def describe_frauds(positive, times, positions, amounts, scores: dict, calibrators: dict) -> list[dict]:
    """One descriptive row per fraud: time, amount, burst, rank and calibrated p under each model."""
    y = np.asarray(positive, dtype=bool)
    burst_ids, burst_sizes = burst_index(times, y)
    model_ranks = {cid: ranks(s, times, positions) for cid, s in scores.items()}
    model_p = {cid: expit(calibrated_logits(s, *calibrators[cid])) for cid, s in scores.items()}
    rows = []
    for i in np.flatnonzero(y):
        t = int(times[i])
        rank = {cid: int(model_ranks[cid][i]) for cid in scores}
        rows.append({
            "time": t, "elapsed_hour": t // 3600, "amount": float(amounts[i]),
            "burst_id": int(burst_ids[i]), "burst_size": burst_sizes[burst_ids[i]],
            "rank": rank, "calibrated_probability": {cid: float(model_p[cid][i]) for cid in scores},
            f"missed_by_both_k{PRIMARY_K}": all(r > PRIMARY_K for r in rank.values()),
            f"missed_by_both_k{SECONDARY_K}": all(r > SECONDARY_K for r in rank.values()),
        })
    return sorted(rows, key=lambda r: r["time"])


def group_summary(rows: list[dict], cids) -> dict:
    """Descriptive summary of a group of fraud rows (no test, no inference)."""
    if not rows:
        return {"n": 0}
    amounts = np.array([r["amount"] for r in rows])
    return {
        "n": len(rows),
        "amount": {"min": float(amounts.min()), "median": float(np.median(amounts)), "max": float(amounts.max()),
                   "n_at_most_1": int((amounts <= 1).sum())},
        "elapsed_hours": dict(sorted({str(h): sum(r["elapsed_hour"] == h for r in rows)
                                      for h in {r["elapsed_hour"] for r in rows}}.items())),
        "n_in_burst_hour": sum(r["elapsed_hour"] == BURST_HOUR for r in rows),
        "n_in_multi_fraud_burst": sum(r["burst_size"] >= 2 for r in rows),
        "n_isolated": sum(r["burst_size"] == 1 for r in rows),
        "median_rank": {cid: float(np.median([r["rank"][cid] for r in rows])) for cid in cids},
        "max_calibrated_probability": {cid: float(max(r["calibrated_probability"][cid] for r in rows))
                                       for cid in cids},
    }


def split_groups(rows: list[dict], k: int, cids) -> dict:
    key = f"missed_by_both_k{k}"
    missed = [r for r in rows if r[key]]
    caught = [r for r in rows if not r[key]]
    only = {cid: sum(all((r["rank"][c] > k) == (c == cid) for c in cids) for r in rows) for cid in cids}
    caught_bursts = {r["burst_id"] for r in caught}
    missed_summary = group_summary(missed, cids)
    if missed:
        missed_summary["n_in_burst_with_a_caught_member"] = sum(r["burst_size"] >= 2 and r["burst_id"] in caught_bursts
                                                                for r in missed)
    return {"k": k, "missed_by_both": missed_summary, "caught_by_at_least_one": group_summary(caught, cids),
            "missed_by_one_model_only": only}


def pr_points(positive, scores, times, positions) -> list[list[float]]:
    """Exact precision-recall step points at each fraud rank (Section 9.2 key; no ties on these scores)."""
    y = np.asarray(positive, dtype=bool)
    fraud_ranks = np.sort(ranks(scores, times, positions)[y])
    n = len(fraud_ranks)
    return [[(i + 1) / n, (i + 1) / int(r)] for i, r in enumerate(fraud_ranks)]


# ---------------------------------------------------------------------------
# Verification gate and analysis
# ---------------------------------------------------------------------------

def analyse(df: pd.DataFrame, config: DatasetConfig, manifest: dict, files: dict, label_free: dict,
            final_results: dict, expect_frozen_bounds: bool = True) -> dict:
    """Gate, then the descriptive analysis. Raises :class:`VerificationStop` on any mismatch."""
    test_mask = (assign_partitions(df, config.time_column) == TEST).to_numpy()
    held = HeldLabels((df.loc[test_mask, config.target_column] == config.positive_label).to_numpy())
    split = r5.split_and_seal(df, config)
    try:
        fitted = r5.refit_pair(split, config, manifest)
        gate_d8 = r5.refit_gate(fitted, split, config, manifest, files[PINNED_DEVELOPMENT_FILES[0][0]])
        test = split["test_features"]
        period = r5.test_period(test, config, expect_frozen_bounds)
        features = list(grid.model_features())
        scores = {f: ranking_scores(fitted[f]["pipeline"], test[features], config.positive_label)
                  for f in (grid.LR, grid.HGB)}
        stage = r5.label_free_stage(scores, test, config, manifest, files, period)
    except r5.HardStop as stop:
        raise VerificationStop(f"Frozen pipeline not reproduced: {stop}") from stop
    stage["manifest_blob_sha256"] = label_free.get("manifest_blob_sha256")
    if r5._normalized(stage) != label_free:
        raise VerificationStop("The rebuilt label-free stage differs from the committed one.")

    gate = {"passed": True}
    y = held.release(gate)
    decisions = manifest["validation_stage_decisions"]
    cid = {f: decisions["selected_configurations"][f]["config_id"] for f in scores}
    times, positions = test[config.time_column].to_numpy(), test.index.to_numpy()
    ks = [row["k"] for row in final_results["fixed_k"]["by_model"][cid[grid.LR]]]
    for f, s in scores.items():
        ranked = bb.RankedScores(s, y, times, positions, True)
        if ranked.average_precision() != final_results["ranking"]["average_precision"][cid[f]]:
            raise VerificationStop(f"{cid[f]}: test AP not reproduced exactly.")
        recorded = [row["tp"] for row in final_results["fixed_k"]["by_model"][cid[f]]]
        if [int(v) for v in ranked.tp_at_k(ks)] != recorded:
            raise VerificationStop(f"{cid[f]}: test TP@K not reproduced exactly.")
    gate.update({
        "steps": ["refit gate D8 (validation and T_cal summaries, calibrators A/B)",
                  "label-free stage rebuilt and equal to reports/phase5b5_label_free_stage.json",
                  "labels released only after the two steps above",
                  "test AP and TP@K of both models equal reports/phase5_final_test_results.json"],
        "refit_gate": gate_d8["record"]})

    calibrators = {cid[f]: (decisions["calibration"][f]["A"], decisions["calibration"][f]["B"]) for f in scores}
    named = {cid[f]: scores[f] for f in scores}
    amounts = test["Amount"].to_numpy()
    rows = describe_frauds(y, times, positions, amounts, named, calibrators)

    validation = split["validation"]
    y_val = (validation[config.target_column] == config.positive_label).to_numpy()
    val_named = {cid[f]: fitted[f]["scores"]["validation"]["decision_function"] for f in scores}
    val_rows = describe_frauds(y_val, validation[config.time_column].to_numpy(), validation.index.to_numpy(),
                               validation["Amount"].to_numpy(), val_named, calibrators)
    legit = ~y
    names = list(named)
    return {
        "label": POSTHOC_LABEL,
        "role": ("descriptive only; never feeds back into any model, threshold, champion, headline or frozen file; "
                 "ideas go to the final report's future-work list only"),
        "definition": {"missed_by_both": f"rank > K under both LR-10 and HGB-14 (Section 9.2 key); primary K = "
                                         f"{PRIMARY_K} (never caught at any frozen K), secondary K = {SECONDARY_K}",
                       "burst": "consecutive frauds with gaps <= 300 s (approved 5B-4 convention)",
                       "decision": "P1-P4, Phase 5C plan, 2026-12-01"},
        "verification_gate": gate,
        "test": labelled(MODEL_GENERATED, {
            "n_rows": int(len(y)), "n_frauds": int(y.sum()),
            "context_amount_legitimate": {"median": float(np.median(amounts[legit])),
                                          "p90": float(np.percentile(amounts[legit], 90))},
            "primary": split_groups(rows, PRIMARY_K, names),
            "secondary": split_groups(rows, SECONDARY_K, names),
            "frauds": rows,
            "precision_recall_points": {c: pr_points(y, s, times, positions) for c, s in named.items()}}),
        "validation_comparison": labelled(MODEL_GENERATED, {
            "partition": "validation (development data; scores from the same refit)",
            "n_frauds": int(y_val.sum()),
            "primary": split_groups(val_rows, PRIMARY_K, names),
            "secondary": split_groups(val_rows, SECONDARY_K, names),
            "frauds": val_rows}),
        "data_note": labelled(OBSERVED_DATASET, {
            "burst_hour": BURST_HOUR,
            "statement": "Time is elapsed seconds since the first transaction; the elapsed hour is not a clock hour"}),
        "limitations": [
            "post-hoc: the groups were defined after the test results were seen",
            "small counts: any pattern is anecdotal and is not generalized",
            "no model, threshold or feature change is proposed or evaluated here",
        ],
    }


def run(root: Path = PROJECT_ROOT, config: DatasetConfig = CREDITCARD) -> dict:
    root = Path(root)
    before = {p: sha256_file(root / p) for p in PROTECTED_FILES}
    lock = json.loads((root / RUN_LOCK_PATH).read_text())
    if lock.get("state") != "completed":
        raise VerificationStop("The final test run is not completed; post-hoc analysis is not allowed.")
    for entry in json.loads((root / MANIFEST_PATH).read_text())["validation_stage_decisions"][
            "development_results_files"]:
        if sha256_file(root / entry["path"]) != entry["sha256"]:
            raise VerificationStop(f"{entry['path']} differs from its pinned SHA-256.")
    if before[LABEL_FREE_STAGE_PATH] != lock["attempts"][-1]["label_free_sha256"] or \
            before[FINAL_RESULTS_PATH] != lock["attempts"][-1]["final_results_sha256"]:
        raise VerificationStop("The committed label-free stage or final results differ from the run lock record.")
    r5.check_environment()
    if verify_dataset(config.path)["status"] != "ok":
        raise VerificationStop("Dataset SHA-256 check failed.")
    out = analyse(pd.read_csv(config.path), config, json.loads((root / MANIFEST_PATH).read_text()),
                  r5.load_development_files(root), json.loads((root / LABEL_FREE_STAGE_PATH).read_text()),
                  json.loads((root / FINAL_RESULTS_PATH).read_text()))
    after = {p: sha256_file(root / p) for p in PROTECTED_FILES}
    if after != before:
        raise VerificationStop("A protected file changed during the analysis.")
    out["protected_files_unchanged"] = before
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Phase 5C missed-fraud analysis ({POSTHOC_LABEL}).")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / OUTPUT_PATH)
    args = parser.parse_args(argv)
    try:
        out = run()
    except (VerificationStop, r5.HardStop) as stop:
        print(f"STOPPED: {stop}", file=sys.stderr)
        return 2
    record = write_result_json(out, args.output)
    primary = out["test"]["primary"]
    print(f"wrote {record['path']} ({record['bytes']} bytes); missed by both at K={PRIMARY_K}: "
          f"{primary['missed_by_both']['n']} of {out['test']['n_frauds']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
