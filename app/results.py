"""Read-only loader for the FraudGuard results dashboard (Phase 5C-d).

Standard library only. It reads exactly the four committed result files in
``FILES`` and returns plain Python values; it never reads the dataset, imports
model or runner code, or recomputes a score. A missing file, invalid JSON or a
missing key raises ``ResultsError`` with a message the page shows instead of
crashing.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
#: Folder holding the result files; tests point it at a temporary folder.
RESULTS_DIR = REPO_ROOT / "reports"
#: The only files the dashboard may read.
FILES = {
    "final": "phase5_final_test_results.json",
    "validation": "phase5b3_results.json",
    "operations_validation": "phase5b4_results.json",
    "posthoc": "phase5c_posthoc_missed_frauds.json",
}
MODELS = ("LR-10", "HGB-14")
ORACLE = "oracle ceiling"


class ResultsError(Exception):
    """A result file or key the dashboard needs is missing or unreadable."""


def load(name: str) -> dict:
    if name not in FILES:
        raise ResultsError(f"'{name}' is not one of the dashboard's result files ({', '.join(FILES)}).")
    return _read(str(RESULTS_DIR / FILES[name]))


@lru_cache(maxsize=None)
def _read(path: str) -> dict:
    file = Path(path)
    shown = f"reports/{file.name}"
    if not file.is_file():
        raise ResultsError(f"Result file missing: {shown}. The dashboard reads only committed result files; "
                           "restore it from the repository.")
    try:
        return json.loads(file.read_text())
    except json.JSONDecodeError as error:
        raise ResultsError(f"{shown} is not valid JSON ({error.msg}, line {error.lineno}).") from None


def get(name: str, path: str):
    """Value at a dotted ``path`` (list items by index) in result file ``name``."""
    obj = load(name)
    for part in path.split("."):
        if isinstance(obj, dict) and part in obj:
            obj = obj[part]
        elif isinstance(obj, list) and part.isdigit() and int(part) < len(obj):
            obj = obj[int(part)]
        else:
            raise ResultsError(f"Key '{path}' not found in reports/{FILES[name]} (missing '{part}').")
    return obj


# --- page data (plain dicts and lists of rows) ---------------------------------------------------

def headline() -> dict:
    h1 = get("final", "headline.H1_lr10_average_precision")
    h2 = {r["k"]: r for r in get("final", "headline.H2_lr10_precision_recall_at_k.rows")}
    h3 = get("final", "headline.H3_paired_delta_ap_hgb_minus_lr")
    return {
        "n_rows": get("final", "test_scope.n_rows"),
        "n_frauds": get("final", "test_scope.n_frauds"),
        "scope_statement": get("final", "test_scope.statement"),
        "ap": h1["average_precision"],
        "ap_interval": tuple(h1["cbb_15_min_95"]),
        "k_rows": h2,
        "ap_by_model": get("final", "ranking.average_precision"),
        "dummy_ap": get("final", "ranking.reference_dummy_prior.average_precision"),
        "delta_ap": h3["delta_ap"],
        "delta_envelope": h3["cbb_envelope_95_by_block_minutes"],
        "delta_label": h3["label"],
        "champion": get("final", "champion_record.champion_config_id"),
        "validation_ap": get("validation", "e1_conditional_bootstrap.observed.average_precision"),
        "validation_n_frauds": get("validation", "data.validation.n_positive"),
    }


def fixed_k_rows() -> list[dict]:
    """Recall and precision at fixed K for both models and the oracle, validation and test."""
    sources = (("validation", get("validation", "fixed_k_comparison.by_model"), {"LR-10": "LR (LR-10)",
                                                                                 "HGB-14": "HGB (HGB-14)"}),
               ("test", get("final", "fixed_k.by_model"), {m: m for m in MODELS}))
    rows = []
    for partition, by_model, keys in sources:
        for model in MODELS:
            if keys[model] not in by_model:
                raise ResultsError(f"Fixed-K results for {model} ({partition}) are missing.")
            for r in by_model[keys[model]]:
                rows.append({"partition": partition, "model": model, "k": r["k"], "tp": r["tp"],
                             "n_frauds": r["n_positive"], "precision": r["precision_at_k"],
                             "recall": r["recall_at_k"], "tie_sensitive": r["ties"]["tie_sensitive"]})
        for r in by_model[keys["LR-10"]]:  # the oracle ceiling depends on the labels only
            rows.append({"partition": partition, "model": ORACLE, "k": r["k"], "tp": None,
                         "n_frauds": r["n_positive"], "precision": None, "recall": r["oracle_recall_ceiling"],
                         "tie_sensitive": False})
    return rows


def _queue_point(entry: dict) -> dict:
    return entry.get("point", entry)


def queue_rows() -> list[dict]:
    """Simulated review queue [H]: one row per partition, capacity, SLA and model."""
    sources = (("validation", get("operations_validation", "step5_time_based_queue.scenarios")),
               ("test", get("final", "time_based_queue.scenarios")))
    rows = []
    for partition, scenarios in sources:
        for s in scenarios:
            for key, entry in s["by_model"].items():
                p = _queue_point(entry)
                block = entry.get("leave_one_15min_block_out", {}).get("range", {}).get("tp")
                burst = entry.get("leave_one_burst_out", {}).get("range", {}).get("tp")
                rows.append({"partition": partition, "capacity": s["queue_capacity_per_hour"],
                             "sla_hours": s["sla_hours"], "weakly_identified": s["weakly_identified"],
                             "model": ORACLE if key.startswith("oracle") else key, "slots": p["n_slots"],
                             "reviewed": p["n_reviewed"], "tp": p["tp"], "n_frauds": p["n_positive"],
                             "recall": p["recall_within_sla"], "precision": p["precision_of_reviewed"],
                             "tp_range_15min_blocks": block, "tp_range_bursts": burst})
    return rows


def cost_rows() -> list[dict]:
    """Review cost per hour [H] at each assumed R, for both threshold rules and both models (test)."""
    rules = (("empirical_threshold_frozen_on_validation", "empirical (frozen on validation)"),
             ("bayes_threshold", "Bayes (p* = 1/R)"))
    rows = []
    by_model = get("final", "cost.by_model")
    for model in MODELS:
        if model not in by_model:
            raise ResultsError(f"Cost results for {model} are missing.")
        for entry in by_model[model]:
            for key, rule in rules:
                p = entry[key]["point"]
                rows.append({"model": model, "rule": rule, "R": entry["R"], "alerts": p["alerts"], "tp": p["tp"],
                             "n_frauds": p["n_positive"], "recall": p["recall"],
                             "cost_per_hour": p["cost_per_hour_in_review_units"],
                             "no_review_cost_per_hour": p["no_review_cost_per_hour"]})
    return rows


def calibration() -> dict:
    out = {}
    for short, model in (("LR", "LR-10"), ("HGB", "HGB-14")):
        test = get("final", f"calibration.by_model.{short}.test")
        cf3 = get("final", f"carry_forward_checks.CF3_under_prediction.observed_expected.{short}")
        out[model] = {"oe": test["observed_expected"], "oe_cbb_15_min": cf3["test_cbb_15_min"]["percentile_95"],
                      "validation_oe": cf3["validation_observed_expected"],
                      "intercept": test["calibration_intercept"], "slope": test["calibration_slope"],
                      "brier_skill": test["brier_skill"], "bins": test["reliability_k_derived_bins"]}
    out["method"] = get("final", "calibration.method")
    out["small_sample_limit"] = get("final", "calibration.small_sample_limit")
    return out


def posthoc() -> dict:
    return {"label": get("posthoc", "label"), "role": get("posthoc", "role"),
            "definition": get("posthoc", "definition"), "gate_passed": get("posthoc", "verification_gate.passed"),
            "test": get("posthoc", "test"), "validation": get("posthoc", "validation_comparison"),
            "limitations": get("posthoc", "limitations"), "data_note": get("posthoc", "data_note.statement")}


def disclosure(name: str, path: str) -> str:
    """Hypothetical disclosure text of a result block; refuses a block not marked hypothetical."""
    block = get(name, path)
    if not block.get("hypothetical") or not block.get("disclosure"):
        raise ResultsError(f"'{path}' in reports/{FILES[name]} is not marked hypothetical.")
    return block["disclosure"]
