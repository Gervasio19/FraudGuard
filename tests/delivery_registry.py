"""Key-number registry shared by the delivery consistency test and the dashboard test (Phase 5C, 5C-d).

Each entry reads one value from a committed result JSON file and formats it as
the documents (and the dashboard) print it. Not a test module (no ``test`` prefix).
"""

from __future__ import annotations

import json

from src.config import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "reports"
README = PROJECT_ROOT / "README.md"
EXECUTIVE = PROJECT_ROOT / "docs" / "EXECUTIVE_SUMMARY.md"
FINAL = PROJECT_ROOT / "docs" / "FINAL_REPORT.md"
REPRO = PROJECT_ROOT / "docs" / "REPRODUCIBILITY.md"


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def _signed(x: float) -> str:
    return f"{x:+.3f}".replace("-", "−")


def registry() -> list[tuple[str, str, tuple]]:
    """(name, expected text, documents that must contain it)."""
    final = _json("phase5_final_test_results.json")
    phase5b3 = _json("phase5b3_results.json")
    posthoc = _json("phase5c_posthoc_missed_frauds.json")
    lr_k = {r["k"]: r for r in final["fixed_k"]["by_model"]["LR-10"]}
    h1 = final["headline"]["H1_lr10_average_precision"]
    h3 = final["headline"]["H3_paired_delta_ap_hgb_minus_lr"]["cbb_envelope_95_by_block_minutes"]["15"]
    n = final["test_scope"]["n_frauds"]
    hgb_k = {r["k"]: r for r in final["fixed_k"]["by_model"]["HGB-14"]}
    k_max = max(lr_k)
    plateau = sorted((round(100 * m[k_max]["recall_at_k"]), m[k_max]["tp"]) for m in (lr_k, hgb_k))
    all3 = (README, EXECUTIVE, FINAL)
    return [
        ("test fraud count", f"{n} frauds", all3),
        ("LR-10 test AP (H1)", f"{h1['average_precision']:.3f}", all3),
        ("H1 interval", f"[{h1['cbb_15_min_95'][0]:.3f}, {h1['cbb_15_min_95'][1]:.3f}]", all3),
        ("delta AP (H3)", f"+{final['ranking']['delta_ap_hgb_minus_lr']:.3f}", all3),
        ("H3 CBB 15-min interval", f"[{_signed(h3['lower'])}, {_signed(h3['upper'])}]", (FINAL,)),
        ("TP@50", f"{lr_k[50]['tp']} of the {n}", all3),
        ("R@50 percent", f"{round(100 * lr_k[50]['recall_at_k'])}%", (README, EXECUTIVE)),
        ("R@50", f"R@50 {lr_k[50]['recall_at_k']:.2f}", (FINAL,)),
        ("R@100 percent", f"{round(100 * lr_k[100]['recall_at_k'])}%", (EXECUTIVE,)),
        ("R@100", f"R@100 {lr_k[100]['recall_at_k']:.2f}", (FINAL,)),
        ("recall plateau", f"{plateau[0][0]}–{plateau[1][0]}% ({plateau[0][1]}–{plateau[1][1]} of {n}; "
                           "LR-10 and HGB-14)", all3),
        ("HGB-14 test AP", f"{final['ranking']['average_precision']['HGB-14']:.3f}", (FINAL,)),
        ("dummy AP", f"{final['ranking']['reference_dummy_prior']['average_precision']:.4f}", (EXECUTIVE, FINAL)),
        ("LR O/E", f"{final['calibration']['by_model']['LR']['test']['observed_expected']['ratio']:.2f}", (FINAL,)),
        ("validation AP LR-10", f"{phase5b3['e1_conditional_bootstrap']['observed']['average_precision']['LR']:.3f}",
         (FINAL,)),
        ("E2 frequency", f"{phase5b3['e2_selection_aware']['gate']['frequency']:.2f}", (FINAL,)),
        ("test rows", f"{final['test_scope']['n_rows']:,}", (FINAL,)),
        ("missed by both (test)", f"{posthoc['test']['primary']['missed_by_both']['n']} of the {n}",
         (README, EXECUTIVE)),
        ("missed by both (test, report)", f"{posthoc['test']['primary']['missed_by_both']['n']} of {n}", (FINAL,)),
        ("missed by both (validation)", f"{posthoc['validation_comparison']['primary']['missed_by_both']['n']} of "
                                        f"{posthoc['validation_comparison']['n_frauds']}", (FINAL,)),
    ]
