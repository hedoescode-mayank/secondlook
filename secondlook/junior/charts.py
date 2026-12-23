"""Matplotlib charts generated from results/results.json."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def guesses_chart(results: dict, out: Path) -> Path:
    """Plot reported vs. predicted 5-guess speed-up by concurrency level."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    by_load = results["paper"]["by_load"]
    loads = sorted(int(k) for k in by_load)
    reported = [by_load[str(k)]["speedup_5_reported"] for k in loads]
    predicted = [by_load[str(k)]["speedup_5_predicted"] for k in loads]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(loads, reported, marker="o", linewidth=2.2, color="#1d4ed8", label="Reported (arXiv:2604.19767)")
    ax.plot(loads, predicted, marker="s", linestyle="--", linewidth=2.2, color="#ea580c", label="Predicted (1-param geometric)")
    for x, r, p in zip(loads, reported, predicted):
        r_off = 9 if r >= p else -14
        p_off = 9 if p > r else -14
        ax.annotate(f"{r:.2f}x", (x, r), textcoords="offset points", xytext=(0, r_off), ha="center", fontsize=8, color="#1d4ed8", fontweight="bold")
        ax.annotate(f"{p:.2f}x", (x, p), textcoords="offset points", xytext=(0, p_off), ha="center", fontsize=8, color="#ea580c", fontweight="bold")

    ax.set_title("PayPal's 5-guess speed-up: reported and predicted", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Simultaneous requests (concurrency)")
    ax.set_ylabel("Speed-up vs. baseline (x)")
    ax.set_xticks(loads)
    ax.set_ylim(bottom=1.0, top=max(max(reported), max(predicted)) * 1.12)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, format="png", dpi=160)
    plt.close(fig)
    return out


def field_chart(results: dict, out: Path) -> Path:
    """Plot greedy draft acceptance rates by JSON field, sorted highest first."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    by_field = results["acceptance_by_field"]
    items = sorted(((f, v["greedy"]) for f, v in by_field.items()), key=lambda kv: (kv[1], kv[0]))
    labels = [f for f, _ in items]
    vals = [v for _, v in items]
    colors = ["#dc2626" if v < 0.3 else "#d97706" if v < 0.85 else "#16a34a" for v in vals]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.barh(labels, vals, color=colors, height=0.62, edgecolor="none")
    for bar, v in zip(bars, vals):
        ax.text(min(v + 0.015, 1.015), bar.get_y() + bar.get_height() / 2, f"{v:.1%}", va="center", fontsize=9, fontweight="bold")

    ax.set_title("How often the small model guesses right", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Greedy match rate (drafter = writer)")
    ax.set_xlim(0.0, 1.12)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, format="png", dpi=160)
    plt.close(fig)
    return out
