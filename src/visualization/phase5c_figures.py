"""Phase 5C delivery figures, built from committed result JSON files only (no data, no model).

* ``phase5c_fixed_k_recall.png``: Recall@K vs K on validation and test, with the
  oracle ceiling (model-generated).
* ``phase5c_ap_summary.png``: AP with CBB 15-min intervals (validation, test) and
  the pre-registered test delta-AP envelope (model-generated).
* ``phase5c_test_pr_curves.png``: test precision-recall curves (model-generated,
  from the verified post-hoc recomputation).
* ``phase5c_missed_frauds.png``: rank of each test fraud over time; frauds missed
  by both models marked (post-hoc, exploratory, after test results were seen).

Colours: LR-10 = categorical slot 1 (blue), HGB-14 = slot 2 (orange), oracle =
neutral grey; every series also differs by marker or line style.

Usage, from the repository root::

    python -m src.visualization.phase5c_figures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import PROJECT_ROOT  # noqa: E402

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
COLOR = {"LR-10": "#257de0", "HGB-14": "#f47230", "oracle": "#7a7a7a"}
MARKER = {"LR-10": "o", "HGB-14": "s", "oracle": "^"}
TEXT = "#333333"
POSTHOC_LABEL = "post-hoc, exploratory, after test results were seen"
TEST_SCOPE = "test: 52 frauds, ~6 evening hours of one day (2013 public dataset)"


def _style(ax):
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)


def _save(fig, path: Path):
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return path


def _load(root: Path, name: str) -> dict:
    return json.loads((root / "reports" / name).read_text())


def fixed_k_recall_figure(phase5b3: dict, final: dict, path: Path) -> Path:
    panels = [
        ("validation (development), 56 frauds", {cid: phase5b3["fixed_k_comparison"]["by_model"][f"{label} ({cid})"]
                                                for label, cid in (("LR", "LR-10"), ("HGB", "HGB-14"))}),
        (TEST_SCOPE, {cid: final["fixed_k"]["by_model"][cid] for cid in ("LR-10", "HGB-14")}),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (title, by_model) in zip(axes, panels):
        ks = [r["k"] for r in by_model["LR-10"]]
        ax.plot(ks, [r["oracle_recall_ceiling"] for r in by_model["LR-10"]], color=COLOR["oracle"], linestyle=":",
                marker=MARKER["oracle"], markersize=5, linewidth=1.5, label="oracle ceiling (labels as scores)")
        for cid, rows in by_model.items():
            ax.plot(ks, [r["recall_at_k"] for r in rows], color=COLOR[cid], marker=MARKER[cid], markersize=6,
                    linewidth=2, label=cid)
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("K (alerts reviewed, whole period ranked at once)", color=TEXT, fontsize=8)
        ax.set_title(title, fontsize=9, color=TEXT)
        ax.set_ylim(0, 1.05)
        _style(ax)
    axes[0].set_ylabel("Recall@K (frauds in top K / all frauds)", color=TEXT, fontsize=8)
    axes[1].legend(fontsize=7, loc="lower right", frameon=False)
    fig.suptitle("Fixed-K recall, frozen LR-10 and HGB-14 (model-generated)", fontsize=10, color=TEXT)
    return _save(fig, path)


def ap_summary_figure(phase5b3: dict, final: dict, path: Path) -> Path:
    val_ap = phase5b3["e1_conditional_bootstrap"]["schemes"]["cbb"]["by_block_minutes"]["15"]["ap"]
    test_boot = final["ranking"]["paired_block_bootstrap"]["schemes"]["cbb"]["by_block_minutes"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    rows = []
    for label, cid in (("LR", "LR-10"), ("HGB", "HGB-14")):
        rows.append((f"{cid}, validation (development)", cid, val_ap[label]["observed"],
                     val_ap[label]["lower"], val_ap[label]["upper"], "o"))
        t = test_boot["15"]["ap"][label]
        rows.append((f"{cid}, test (final)", cid, t["observed"], t["lower"], t["upper"], "D"))
    for i, (name, cid, obs, lo, hi, marker) in enumerate(rows):
        y = len(rows) - 1 - i
        left.plot([lo, hi], [y, y], color=COLOR[cid], linewidth=2)
        left.plot([obs], [y], marker=marker, color=COLOR[cid], markersize=8, linestyle="none")
        left.annotate(f"{obs:.3f} [{lo:.3f}, {hi:.3f}]", (hi, y), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=7, color=TEXT)
    left.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=8)
    left.set_xlim(0.4, 1.12)
    left.set_xlabel("average precision, 95% CBB 15-min interval", color=TEXT, fontsize=8)
    left.set_title("AP: validation (56 frauds) vs test (52 frauds)", fontsize=9, color=TEXT)
    _style(left)
    minutes = ["10", "15", "30"]
    for i, m in enumerate(minutes):
        d = test_boot[m]["delta_ap_hgb_minus_lr"]
        right.plot([d["lower"], d["upper"]], [i, i], color=TEXT, linewidth=2)
        right.plot([d["observed"]], [i], marker="D", color=TEXT, markersize=7, linestyle="none")
    right.axvline(0, color=COLOR["oracle"], linestyle="--", linewidth=1)
    right.set_yticks(range(3), [f"CBB {m} min" for m in minutes], fontsize=8)
    right.set_xlabel("test delta AP = AP(HGB-14) - AP(LR-10), 95% interval", color=TEXT, fontsize=8)
    right.set_title("H3: every interval contains 0", fontsize=9, color=TEXT)
    _style(right)
    fig.suptitle("Average precision with block-bootstrap intervals (model-generated). " + TEST_SCOPE[0].upper() + TEST_SCOPE[1:],
                 fontsize=9, color=TEXT)
    return _save(fig, path)


def pr_curve_figure(posthoc: dict, final: dict, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for cid, points in posthoc["test"]["precision_recall_points"].items():
        recall = [0.0] + [p[0] for p in points]
        precision = [points[0][1]] + [p[1] for p in points]
        ax.step(recall, precision, where="pre", color=COLOR[cid], linewidth=2,
                linestyle="-" if cid == "LR-10" else "--",
                label=f"{cid} (AP {final['ranking']['average_precision'][cid]:.3f})")
    prevalence = final["test_scope"]["prevalence"]
    ax.axhline(prevalence, color=COLOR["oracle"], linestyle=":", linewidth=1.2,
               label=f"prior-only reference (AP {prevalence:.4f})")
    ax.set_xlabel("recall", color=TEXT, fontsize=8)
    ax.set_ylabel("precision", color=TEXT, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 1.0)
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    ax.set_title(f"Precision-recall on test (model-generated)\n{TEST_SCOPE}", fontsize=9, color=TEXT)
    _style(ax)
    return _save(fig, path)


def missed_fraud_figure(posthoc: dict, path: Path) -> Path:
    rows = posthoc["test"]["frauds"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.axvspan(42, 43, color="#e6e6e6", zorder=0)
    ax.text(42.5, 40000, "elapsed hour 42\n(18 of 52 frauds)", ha="center", va="bottom", fontsize=7, color=TEXT)
    for k in (100, 500):
        ax.axhline(k, color=COLOR["oracle"], linestyle="--", linewidth=1)
        ax.text(48.38, k * 0.82, f"K = {k}", ha="right", va="bottom", fontsize=7, color=TEXT)
    groups = ((False, "caught by at least one model at K = 500", COLOR["LR-10"], "o"),
              (True, "missed by both models at K = 500", COLOR["HGB-14"], "X"))
    for missed, label, color, marker in groups:
        sel = [r for r in rows if r["missed_by_both_k500"] == missed]
        ax.scatter([r["time"] / 3600 for r in sel], [min(r["rank"].values()) for r in sel], s=46, color=color,
                   marker=marker, edgecolors="white", linewidths=0.8, label=f"{label} ({len(sel)})", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(60000, 0.8)
    ax.set_xlim(42, 48.4)
    ax.set_xlabel("elapsed time since the first transaction (hours; not clock time)", color=TEXT, fontsize=8)
    ax.set_ylabel("best rank over LR-10 and HGB-14 (1 = top alert)", color=TEXT, fontsize=8)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.set_title(f"Test frauds by time and rank: {POSTHOC_LABEL.upper()}\n{TEST_SCOPE}", fontsize=9, color=TEXT)
    _style(ax)
    return _save(fig, path)


def make_all(root: Path = PROJECT_ROOT, out_dir: Path = FIGURES_DIR) -> list[Path]:
    root = Path(root)
    phase5b3, final = _load(root, "phase5b3_results.json"), _load(root, "phase5_final_test_results.json")
    posthoc = _load(root, "phase5c_posthoc_missed_frauds.json")
    return [fixed_k_recall_figure(phase5b3, final, out_dir / "phase5c_fixed_k_recall.png"),
            ap_summary_figure(phase5b3, final, out_dir / "phase5c_ap_summary.png"),
            pr_curve_figure(posthoc, final, out_dir / "phase5c_test_pr_curves.png"),
            missed_fraud_figure(posthoc, out_dir / "phase5c_missed_frauds.png")]


def main() -> int:
    for path in make_all():
        print(f"wrote {path.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
