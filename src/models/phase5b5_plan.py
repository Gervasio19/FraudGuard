"""Frozen Phase 5B-5 test-evaluation plan and conventions (protocol Section 4.2, steps 9-11).

The owner and mentor approved the Phase 5B-5 plan on 2026-12-01: decisions
D1-D10 as recommended, plus D11 (pre-registered headline) and D12 (failed-run
rule). This module only *declares* them. It reads no data, fits nothing and
draws no random numbers. The freeze manifest copies :func:`test_evaluation_plan`
and :func:`conventions` verbatim, and the manifest validator refuses a manifest
whose copies differ from this module. Changing a value here after the manifest
is frozen therefore blocks the guarded test runner.

Nothing here is a test result: no test row has been scored or labelled.
"""

from __future__ import annotations

import copy

from src.data.split import VALIDATION_END_TIME

# ---------------------------------------------------------------------------
# Paths (repository-relative)
# ---------------------------------------------------------------------------

MANIFEST_PATH = "reports/phase5_freeze_manifest.json"
FINAL_RESULTS_PATH = "reports/phase5_final_test_results.json"
LABEL_FREE_STAGE_PATH = "reports/phase5b5_label_free_stage.json"
RUN_LOCK_PATH = "reports/phase5b5_run_lock.json"
FAILED_ATTEMPTS_DIR = "reports/phase5b5_failed_attempts"
#: Paths the guarded runner writes; they are ignored by its clean-tree check.
RUNNER_OUTPUT_PATHS = (FINAL_RESULTS_PATH, LABEL_FREE_STAGE_PATH, RUN_LOCK_PATH, FAILED_ATTEMPTS_DIR)
#: Code that must be unchanged between the manifest's code commit and the test run.
GUARDED_CODE_PATHS = ("src", "tests", "requirements.txt", "requirements-notebook.txt")

#: Development result files pinned by SHA-256 in the manifest; the runner reads the first three.
PINNED_DEVELOPMENT_FILES = (
    ("reports/phase5b2_grid_results.json",
     "28-configuration grid; refit gate (D8): the selected pair's validation and T_cal score summaries"),
    ("reports/phase5b3_results.json",
     "calibrators, validation K-derived edges, champion decision (step 7), validation O/E"),
    ("reports/phase5b4_results.json",
     "frozen per-R thresholds (step 5) and validation alert rates for the drift check"),
    ("reports/phase5b1_results.json", "context only (T_fit / T_cal partition, Phase 4 continuity); not read"),
    ("reports/phase5b2_results.json", "context only (experiments E0-E3); not read"),
)
RUNNER_READS = PINNED_DEVELOPMENT_FILES[:3]

# ---------------------------------------------------------------------------
# Test partition facts [D] (Phase 3 report, Sections 3.4 and 7)
# ---------------------------------------------------------------------------

TEST_START_TIME = VALIDATION_END_TIME + 1  # 151,329
TEST_END_TIME = 172_792
TEST_N_ROWS = 42_721
TEST_N_FRAUDS = 52
TEST_ELAPSED_HOURS = (18, 19, 20, 21, 22, 23)
TEST_SCOPE_STATEMENT = (
    "The test partition represents hour values 18-23 (elapsed hour modulo 24, not clock time) of the second "
    "day of one approximately 48-hour dataset: Time 151,329-172,792, 42,721 transactions, 52 frauds, measured "
    "prevalence 0.1217%. Of those frauds, 18 fall in a single elapsed hour (hour 42). Any final test result "
    "describes model behaviour in that window at that prevalence. It does not describe night-time traffic, "
    "other days, or production performance. (Phase 3 report, Section 7.)"
)

# ---------------------------------------------------------------------------
# Decisions (owner + mentor, 2026-12-01)
# ---------------------------------------------------------------------------

D7_WORDING = ("Confirmatory comparison on test; the champion decided at step 7 is unchanged "
              "(test never feeds back).")

HEADLINE = [
    {"id": "H1", "quantity": "LR-10 (champion) test average precision",
     "score": "uncalibrated decision_function",
     "uncertainty": "circular block bootstrap (CBB), 15-min blocks, B = 5,000, percentile 95% interval"},
    {"id": "H2", "quantity": "LR-10 Precision@K and Recall@K at K = 50 and K = 100",
     "with": "boundary-tie ranges [TP_min, TP_max] under the Section 9.2 key"},
    {"id": "H3", "quantity": "paired delta AP = AP(HGB-14) - AP(LR-10) on test",
     "uncertainty": "CBB at 10, 15 and 30 min (the pre-registered envelope), B = 5,000 each",
     "label": "confirmatory; it cannot change the champion",
     "wording": D7_WORDING},
]

FAILED_RUN_RULE = {
    "before_labels_joined": ("If the run fails before the test labels are joined (the label-free stage is not "
                             "yet hashed, or is hashed but the 'labels_joined' marker is not written), it may "
                             "be rerun after a fix. The rerun is logged in the run lock with its reason."),
    "after_labels_joined": ("If the run fails after the test labels are joined, a rerun is allowed only to fix "
                            "a technical error. It is logged as a deviation, it changes no frozen decision, "
                            "threshold, metric list or headline, and the earlier partial output is kept."),
    "completed": "A completed run is never rerun.",
    "lock_markers": ["started", "label_free_done", "labels_joined", "completed", "failed"],
    "implementation": ("two-phase run lock in reports/phase5b5_run_lock.json; partial outputs of a failed "
                       "attempt are moved to reports/phase5b5_failed_attempts/attempt_<n>/, never deleted"),
}

DECISIONS = {
    "D1": "freeze-manifest schema version 2: added items inside validation_stage_decisions, a conventions "
          "block and a test_evaluation_plan block; validator and tests updated",
    "D2": "step 10 is a separate commit that changes only the acknowledgment and approval fields; the runner "
          "checks that the manifest differs from its freeze-commit version in those fields only",
    "D3": "test K-derived reliability edges, alert sets and queue reviewed sets are computed in a label-free "
          "stage inside the run, written to disk and hashed before the test labels are joined",
    "D4": "no retrospective test optimum (no cost regret per R on test) is computed",
    "D5": "queue and cost uncertainty on test: point estimates plus leave-one-15-min-block-out and "
          "leave-one-burst-out ranges (approved W2 conventions; clock kept)",
    "D6": "carry-forward checks as listed in carry_forward_checks; descriptive only, no cutoffs",
    "D7": D7_WORDING,
    "D8": "refit gate: exact equality to the recorded grid summaries and to the manifest's A/B; on mismatch a "
          "hard stop and no test scoring",
    "D9": "calibration sensitivities (isotonic, C-B, C-F) are not run on test; only the frozen C-A sigmoid",
    "D10": "SLA 4 h is kept in all 12 queue scenarios, flagged weakly identified, with the drain sensitivity",
    "D11": "pre-registered headline (see headline); everything else is secondary or descriptive; the report "
           "leads with exactly the headline results",
    "D12": "failed-run rule (see failed_run_rule), implemented in the two-phase run lock",
}

CARRY_FORWARD_CHECKS = [
    {"id": "CF1", "item": "alert-volume drift at frozen thresholds, especially at small K",
     "computed": "test alerts per hour at (a) the validation score-at-K thresholds and (b) the frozen empirical "
                 "cost thresholds, against the validation alerts per hour, as a ratio; per model and per K or R",
     "stage": "label-free"},
    {"id": "CF2", "item": "unstable LR configuration selection",
     "computed": "stated as a validation-stage limitation; no other LR configuration is scored on test"},
    {"id": "CF3", "item": "under-prediction (validation O/E about 1.2-1.3) and the Bayes-vs-empirical gap",
     "computed": "test O/E with its CBB 15-min interval next to the validation O/E; empirical minus Bayes "
                 "threshold on test (alerts, TP, cost per hour) per R"},
    {"id": "CF4", "item": "LR-10 and HGB-14 operationally within one fraud of each other",
     "computed": "delta TP@K at equal alert volume with paired CBB 15-min intervals; difference in frauds "
                 "caught in each queue scenario"},
]

NOT_RUN_ON_TEST = [
    "any configuration other than LR-10 and HGB-14 (plus the prior-only DummyClassifier reference)",
    "any retrospective test optimum, including cost regret per R (D4)",
    "isotonic, C-B and C-F calibration sensitivities (D9)",
    "the bucketed top-k cross-check and the W1 -> W2 replay (validation-stage analyses)",
    "any refit, recalibration or threshold change",
]

TEST_REPLICATES = {
    "conditional_primary": 5_000,
    "conditional_sensitivity": 2_000,
    "calibration_evaluation": 5_000,
    "iid_continuity": 2_000,
}


_TEST_EVALUATION_PLAN: dict = {
    "decided": "owner + mentor review of the Phase 5B-5 plan, 2026-12-01 (D1-D10 as recommended; D11, D12 added)",
    "frozen_pair": {"champion": "LR-10", "challenger": "HGB-14",
                    "reference": "DummyClassifier(strategy='prior') fitted on T_fit; reported only"},
    "test_partition": {
        "time": [TEST_START_TIME, TEST_END_TIME], "n_rows": TEST_N_ROWS, "n_frauds": TEST_N_FRAUDS,
        "elapsed_hour_values": list(TEST_ELAPSED_HOURS), "day": 2,
        "source": "Phase 3 report Sections 3.4 and 7 [D]; the frauds were known when the split was designed",
        "scope_statement": TEST_SCOPE_STATEMENT,
        "period_for_bootstrap_and_rates": "frozen partition bounds [151,329, 172,792]",
        "queue_clock": "first and last test Time (5B-4 convention: the evaluated partition's own period)",
    },
    "procedure": [
        "preconditions (refusal before any data read): frozen, valid, committed manifest; acknowledgment "
        "present; manifest diff since its freeze commit limited to acknowledgment fields (D2); clean tree; "
        "guarded code unchanged since the manifest's code commit; pinned development files match; run lock "
        "permits this attempt (D12)",
        "NumPy 2.3.2 and dataset SHA-256 (hard stops)",
        "split by Time alone; test labels are sealed before any model is fitted",
        "refit LR-10 and HGB-14 on T_fit; refit gate D8 (hard stop, no test scoring on mismatch)",
        "score the test features once (decision_function)",
        "label-free stage (D3): score summaries, test K-derived edges, fixed-K reviewed sets, alert sets at "
        "the frozen thresholds, queue reviewed sets, CF1 drift; written to disk and hashed",
        "lock marker 'labels_joined', then the labels are unsealed against the label-free hash",
        "metrics; every alert set used is checked against its label-free hash",
    ],
    "headline": HEADLINE,
    "secondary": "every other reported quantity is secondary or descriptive (D11)",
    "metrics": {
        "ranking": "AP (both models, dummy), ROC-AUC (context); paired delta AP: CBB 5/10/15/30 min (B = 5,000), "
                   "MBB and stationary at the same lengths (B = 2,000), 15-min block jackknife, stratified "
                   "i.i.d. continuity (B = 2,000)",
        "fixed_k": "P@K, R@K, boundary-tie ranges, oracle ceiling, fraud value captured (with leave-largest-out), "
                   "alerts per hour, FP per TP; analyst-hours under the assumed review minutes [H]",
        "time_based_queue": "12 assumed (capacity, SLA) scenarios [H], oracle ceiling, drain sensitivity; "
                            "leave-one-out ranges (D5); SLA 4 h flagged weakly identified (D10)",
        "cost": "per assumed R [H] at the frozen empirical and Bayes thresholds: alerts, TP, cost per hour, "
                "no-review and oracle references; leave-one-out ranges (D5)",
        "calibration": "C-A sigmoid only (D9): O/E with Garwood and CBB 15-min intervals, intercept and slope "
                       "with profile-likelihood and CBB intervals, Brier, Brier skill, log loss, reliability with "
                       "decade bins and test K-derived bins (Clopper-Pearson)",
    },
    "carry_forward_checks": CARRY_FORWARD_CHECKS,
    "not_run_on_test": NOT_RUN_ON_TEST,
    "replicates": TEST_REPLICATES,
    "decisions": DECISIONS,
    "failed_run_rule": FAILED_RUN_RULE,
    "outputs": {"final_results": FINAL_RESULTS_PATH, "label_free_stage": LABEL_FREE_STAGE_PATH,
                "run_lock": RUN_LOCK_PATH, "failed_attempts": FAILED_ATTEMPTS_DIR},
    "post_test_rule": ("test results never change a decision; a defect found after test is fixed and reported "
                       "as a post-test correction with both results shown (protocol Section 12.1)"),
}

_CONVENTIONS: dict = {
    "source": "conventions fixed and approved in Phases 5B-3 and 5B-4; applied unchanged on test",
    "phase5b3": {
        "D5_calibration_evaluation_bootstrap": "CBB, 15-min blocks, B = 5,000; separate analysis from E1; fresh "
                                               "default_rng(0)",
        "D7_bootstrap": "zero-fraud replicates dropped and counted; stationary bootstrap with geometric lengths of "
                        "mean L, truncated at T",
        "k_derived_edges": "score of the K-th ranked row under the Section 9.2 key; label-free",
        "own_platt_fitter": "damped Newton (Lin, Lin and Weng 2007) on decision_function scores; A = -a_, B = -b_",
    },
    "phase5b4": {
        "queue_event_ordering": "protocol Section 9.3 (R4-04): first slot t0 + delta; inclusive SLA boundary; "
                                "expiry before selection; idle slots lost; expired vs censored at tau_last + "
                                "delta; censored counted as not caught; drain as a sensitivity",
        "D3_empirical_threshold": "candidates = unique scores + review none; alert iff score >= t; exact float64 "
                                  "cost comparison; cost ties to the higher threshold; decision_function scale",
        "bayes_threshold": "calibrated logit z = A * s + B >= logit(1/R) (inclusive)",
        "matched_budget_k": "K = the queue's number of review slots (validation recall-gap analysis only)",
        "bucket_proration": "edges t0 + o + j*S, half-open, clipped; partial bucket gets floor(c * length / 3600)",
        "peak_backlog": "max over slots of eligible unreviewed rows (and frauds) after expiry, before selection",
        "p90_delay": "NumPy linear-interpolation 90th percentile of review time - arrival",
        "leave_one_out": "leave-one-burst-out removes only the fraud rows of one burst (frauds with gaps <= "
                         "300 s); leave-one-15-min-block-out removes all rows of one block; the clock (period "
                         "and slots) is kept in both",
        "cost_per_hour": "divides by the nominal period duration",
    },
    "ranking": "decision_function; order = score descending, Time ascending, file position ascending; exact "
               "float64 equality, no tolerance (Addendum C5)",
}


def test_evaluation_plan() -> dict:
    """Deep copy of the frozen test-evaluation plan (JSON-serializable)."""
    return copy.deepcopy(_TEST_EVALUATION_PLAN)


def conventions() -> dict:
    """Deep copy of the frozen conventions block (JSON-serializable)."""
    return copy.deepcopy(_CONVENTIONS)
