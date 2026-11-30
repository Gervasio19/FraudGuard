"""Phase 5B-4 figures (protocol Section 11.2, item 8): queue recall vs capacity, cost per hour vs R.

Both combine model scores with **assumed** inputs (capacities, SLAs, R), so
their titles carry the hypothetical label. PNG, non-interactive ``Agg`` backend.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.evaluation.evidence_labels import HYPOTHETICAL_FIGURE_LABEL  # noqa: E402

_STYLE = {"oracle_labels_as_scores": {"color": "0.45", "linestyle": ":", "marker": "s"}}


def _save(fig, path: Path | None):
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, metadata={"Software": None})
    return fig


def queue_recall_figure(scenarios: list[dict], partition_note: str, path: Path | None = None):
    """Online-queue recall within SLA vs assumed capacity, one panel per assumed SLA."""
    slas = sorted({row["sla_hours"] for row in scenarios})
    fig, axes = plt.subplots(1, len(slas), figsize=(4.2 * len(slas), 4.2), sharey=True)
    for ax, s in zip(axes, slas):
        rows = sorted((r for r in scenarios if r["sla_hours"] == s), key=lambda r: r["queue_capacity_per_hour"])
        capacities = [r["queue_capacity_per_hour"] for r in rows]
        for name in rows[0]["by_model"]:
            label = "oracle (labels as scores; reference)" if name in _STYLE else name
            ax.plot(capacities, [r["by_model"][name]["recall_within_sla"] for r in rows], label=label,
                    **{"marker": "o", **_STYLE.get(name, {})})
        ax.set_xscale("log")
        ax.set_xticks(capacities, [str(c) for c in capacities])
        ax.set_xlabel("ASSUMED capacity c (reviews per hour)")
        ax.set_title(f"ASSUMED SLA {s:g} h" + (" (weakly identified)" if rows[0]["weakly_identified"] else ""),
                     fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("SIMULATED recall within SLA (frauds reviewed / all frauds)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"{HYPOTHETICAL_FIGURE_LABEL}\nOnline review queue, {partition_note}", fontsize=9)
    return _save(fig, path)


def cost_per_hour_figure(by_model: dict, partition_note: str, path: Path | None = None):
    """Cost per hour (review units) vs assumed R at the Bayes and the empirical threshold, with no review."""
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    no_review_drawn = False
    for name, block in by_model.items():
        rows = block["review_cost"]
        rs = [r["R"] for r in rows]
        line = ax.plot(rs, [r["empirical_cost_minimizing"]["cost_per_hour_in_review_units"] for r in rows],
                       marker="o", label=f"{name}: empirical threshold (in-sample)")[0]
        if "cost_per_hour_in_review_units" in rows[0]["bayes"]:
            ax.plot(rs, [r["bayes"]["cost_per_hour_in_review_units"] for r in rows], marker="^", linestyle="--",
                    color=line.get_color(), label=f"{name}: Bayes p* = 1/R (calibrated)")
        if not no_review_drawn:
            ax.plot(rs, [r["no_review_cost_per_hour"] for r in rows], color="0.5", linestyle=":",
                    label="no review (all frauds missed)")
            no_review_drawn = True
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ASSUMED R = cost of a missed fraud in review units")
    ax.set_ylabel("SIMULATED cost per hour of traffic (review units, not money)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    ax.set_title(f"{HYPOTHETICAL_FIGURE_LABEL}\n{partition_note}", fontsize=8)
    return _save(fig, path)
