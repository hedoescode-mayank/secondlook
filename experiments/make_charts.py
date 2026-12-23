"""Generate all publication-grade PNG charts from results/results.json and results/advanced_results.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secondlook.junior.charts import field_chart, guesses_chart  # noqa: E402

RES_DIR = ROOT / "results"


def _style_ax(ax, title: str, xlabel: str, ylabel: str):
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.spines[["top", "right"]].set_visible(False)


def chart_theory_breakthrough(adv: dict, out: Path):
    tc = adv["speculation_advanced"]["theory_comparison"]
    gs = [1, 2, 3, 5]
    meas = [tc[str(g)]["measured_tps"] for g in gs]
    homo = [tc[str(g)]["homo_pred_tps"] for g in gs]
    schema = [tc[str(g)]["schema_pred_tps"] for g in gs]
    h_err = [abs(tc[str(g)]["homo_err_pct"]) for g in gs]
    s_err = [abs(tc[str(g)]["schema_err_pct"]) for g in gs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.arange(len(gs))
    w = 0.26
    ax1.bar(x - w, meas, w, label="Measured", color="#0f172a")
    ax1.bar(x, homo, w, label="Homogeneous (H4)", color="#ea580c")
    ax1.bar(x + w, schema, w, label="Schema-Aware Markov", color="#16a34a")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"g={g}" for g in gs])
    _style_ax(ax1, "Tokens per step: measured vs. theories", "Fixed draft count (g)", "Large-model tokens / step")
    ax1.legend(frameon=False, fontsize=8.5)

    ax2.bar(x - 0.17, h_err, 0.32, label="Homogeneous error %", color="#ea580c")
    ax2.bar(x + 0.17, s_err, 0.32, label="Schema-Aware error %", color="#16a34a")
    ax2.axhline(10.0, color="#dc2626", linestyle="--", linewidth=1.3, label="H4 10% threshold")
    for xi, he, se in zip(x, h_err, s_err):
        ax2.text(xi - 0.17, he + 0.4, f"{he:.1f}%", ha="center", fontsize=8, color="#ea580c", fontweight="bold")
        ax2.text(xi + 0.17, se + 0.4, f"{se:.1f}%", ha="center", fontsize=8, color="#16a34a", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"g={g}" for g in gs])
    ax2.set_ylim(0, max(max(h_err), 12.0) * 1.25)
    _style_ax(ax2, "Absolute prediction error (H4 fixed)", "Fixed draft count (g)", "|Predicted - Measured| / Measured (%)")
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out, format="png", dpi=160)
    plt.close(fig)


def chart_safety_pareto(adv: dict, out: Path):
    rc = adv["safety_advanced"]["risk_coverage_curves"]
    crc = adv["safety_advanced"]["conformal_risk_control_99pct"]["field_plus_prompt_lm"]
    styles = {
        "baseline_sum_logp": ("Baseline sum(logp)", "#64748b", "--", "o"),
        "field_aware_0ms": ("Field-aware (0.0 ms)", "#2563eb", "-", "s"),
        "prompt_lm_only": ("BiPromptLM only (request)", "#d97706", "-.", "^"),
        "field_plus_prompt_lm": ("Field + BiPromptLM", "#16a34a", "-", "D"),
        "full_with_checker": ("Full (+ checker)", "#7c3aed", ":", "v"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    for k, (label, col, ls, mk) in styles.items():
        pts = rc[k]
        xs = [p["ask_share"] * 100 for p in pts]
        ys_caught = [p["caught"] * 100 for p in pts]
        ys_risk = [p["residual_wrong_rate"] * 100 for p in pts]
        ax1.plot(xs, ys_caught, label=label, color=col, linestyle=ls, marker=mk, markersize=4, linewidth=1.9)
        ax2.plot(xs, ys_risk, label=label, color=col, linestyle=ls, marker=mk, markersize=4, linewidth=1.9)

    # Mark Conformal Risk Control (99% guaranteed) operating points for field_plus_prompt_lm
    for alpha_s in ("0.02", "0.05", "0.10"):
        d = crc.get(alpha_s)
        if d and d["feasible"]:
            ax2.scatter(
                [d["test_ask_share"] * 100],
                [d["test_residual_wrong_rate"] * 100],
                s=95, facecolors="none", edgecolors="#dc2626", linewidths=2.0, zorder=6,
            )
            ax2.annotate(
                f"CRC α≤{int(float(alpha_s)*100)}%",
                (d["test_ask_share"] * 100, d["test_residual_wrong_rate"] * 100),
                textcoords="offset points", xytext=(6, 6), fontsize=7.5, color="#dc2626", fontweight="bold",
            )

    _style_ax(ax1, "Wrong purchases caught vs. ask rate", "Orders escalated to user (%)", "Wrong purchases caught (%)")
    ax1.set_ylim(0, 105)
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    _style_ax(ax2, "Residual risk on auto-approved orders", "Orders escalated to user (%)", "Wrong purchase rate left (%)")
    ax2.set_ylim(0, max(rc["baseline_sum_logp"][0]["residual_wrong_rate"] * 100 * 1.15, 10))
    ax2.legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out, format="png", dpi=160)
    plt.close(fig)


def chart_ood_robustness(adv: dict, out: Path):
    ood = adv["safety_advanced"]["ood_noise_shift"]
    noises = sorted(ood.keys(), key=float)
    x = [float(n) * 100 for n in noises]
    series = {
        "baseline_sum_logp": ("Baseline sum(logp)", "#64748b", "--", "o"),
        "field_aware_0ms": ("Field-aware (0.0 ms)", "#2563eb", "-", "s"),
        "prompt_lm_only": ("BiPromptLM only", "#d97706", "-.", "^"),
        "field_plus_prompt_lm": ("Field + BiPromptLM", "#16a34a", "-", "D"),
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    for k, (lbl, col, ls, mk) in series.items():
        ax1.plot(x, [ood[n][f"{k}_auroc"] for n in noises], label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0)
        ax2.plot(x, [ood[n][f"{k}_caught_20"] * 100 for n in noises], label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0)
    ax1.set_xticks(x)
    ax2.set_xticks(x)
    _style_ax(ax1, "OOD noise shift: AUROC (no retraining)", "Word corruption rate (%)", "AUROC")
    ax1.set_ylim(0.5, 1.02)
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    _style_ax(ax2, "OOD noise shift: caught @ 20% ask rate", "Word corruption rate (%)", "Wrong orders caught (%)")
    ax2.set_ylim(0, 105)
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, format="png", dpi=160)
    plt.close(fig)


def chart_paypal_roofline(adv: dict, out: Path):
    pd = adv["paypal_deep"]
    loads = sorted(int(k) for k in pd["by_load"])
    r_imp = [pd["by_load"][str(l)]["r_implied"] for l in loads]
    r_fit = pd["roofline_cost_fit"]["predicted_by_load_log"]
    spare3 = [pd["by_load"][str(l)]["spare_ms_with_3"] for l in loads]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax1.plot(loads, r_imp, marker="o", linewidth=2.2, color="#1d4ed8", label="Implied draft cost r")
    ax1.plot(loads, r_fit, linestyle="--", linewidth=2.0, color="#ea580c", label=f"Log2 roofline fit (R²={pd['roofline_cost_fit']['log_r2']:.2f})")
    ax1.axhline(0.0, color="#94a3b8", linewidth=1.0, linestyle=":")
    ax1.set_xticks(loads)
    _style_ax(ax1, "Draft cost r vs. concurrency (Paper assumed c≈0)", "Simultaneous requests", "Cost per guess (r)")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    cols = ["#16a34a" if s > 50 else "#d97706" if s > 0 else "#dc2626" for s in spare3]
    bars = ax2.bar([str(l) for l in loads], spare3, color=cols, width=0.58)
    ax2.axhline(0, color="#0f172a", linewidth=1.0)
    for b, s in zip(bars, spare3):
        va = "bottom" if s >= 0 else "top"
        off = 18 if s >= 0 else -18
        ax2.text(b.get_x() + b.get_width() / 2, s + off, f"{s:+d} ms", ha="center", va=va, fontsize=8, fontweight="bold")
    ax2.set_ylim(min(spare3) - 180, max(spare3) + 180)
    _style_ax(ax2, "Time left under 2 s SLA (Spec-3)", "Simultaneous requests", "Spare budget (ms)")

    fig.tight_layout()
    fig.savefig(out, format="png", dpi=160)
    plt.close(fig)


def main():
    base = json.loads((RES_DIR / "results.json").read_text())
    adv = json.loads((RES_DIR / "advanced_results.json").read_text())
    guesses_chart(base, RES_DIR / "paypal_5_guess.png")
    field_chart(base, RES_DIR / "field_acceptance.png")
    chart_theory_breakthrough(adv, RES_DIR / "theory_breakthrough.png")
    chart_safety_pareto(adv, RES_DIR / "safety_pareto.png")
    chart_ood_robustness(adv, RES_DIR / "ood_robustness.png")
    chart_paypal_roofline(adv, RES_DIR / "paypal_roofline.png")
    print("Generated 6 charts in results/")


if __name__ == "__main__":
    main()
