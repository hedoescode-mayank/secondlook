"""End-to-end advanced experiments for Second Look.

1. Re-verifies PayPal paper (arXiv:2604.19767v1) including t=0.5, raw Prometheus counts, Table 7 discrepancy,
   and roofline concurrency fit r(c).
2. Evaluates non-homogeneous schema-aware theory (fixing failed H4!) and adaptive Dinkelbach speculation.
3. Trains strictly self-supervised BiPromptLM on CLEAN requests (noise=0.0) and evaluates the full
   critical-safety verification stack + Conformal Risk Control (Learn-Then-Test, 99% confidence)
   across uniform and asymmetric safety-critical cost matrices and OOD noise shifts (0%, 5%, 10%, 15%).

Writes results/advanced_results.json and results/prompt_lm.pt.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from secondlook import paper  # noqa: E402
from secondlook.check import ask_user, caught_at  # noqa: E402
from secondlook.decode import plain, speculative, speculative_adaptive  # noqa: E402
from secondlook.model import GPT  # noqa: E402
from secondlook.orders import END, FIELDS, ID, PAD, SEP, VOCAB, field_of, order_words, parse, sample  # noqa: E402
from secondlook.safety import (  # noqa: E402
    CRITICAL,
    CRITICAL_COSTS,
    BiPromptLM,
    auprc,
    auroc,
    calibration_metrics,
    conformal_risk_control,
    field_uncertainty_pass,
    fit_logistic_std,
    lexical_grounding_features,
    order_cost,
    suspect_field,
)
from secondlook.theory import (  # noqa: E402
    acceptance_rate,
    best_guesses,
    chance_from_rate,
    cost_per_guess,
    fit_roofline_cost,
    predict_schema_step,
    speedup,
    tokens_per_step,
)
from train import SHAPES  # noqa: E402

torch.set_num_threads(1)
WRONG_COST = 31.43


def load_model(name: str) -> GPT:
    net = GPT(*SHAPES[name][:2])
    net.load_state_dict(torch.load(ROOT / "results" / f"{name}.pt", weights_only=True))
    return net.eval()


def batch_with_noise(n: int, rng, noise: float = 0.05, length: int = 72):
    x, start, truth = np.full((n, length), PAD), np.zeros(n, int), []
    for i in range(n):
        text, order = sample(rng, noise=noise)
        ids = [ID["<go>"], *(ID[w] for w in text), SEP, *(ID[w] for w in order_words(order))]
        x[i, : len(ids)], start[i] = ids, len(text) + 2
        truth.append(order)
    return x, start, truth


@torch.inference_mode()
def write_all(net, x, start):
    out = np.full(x.shape, PAD)
    for n in np.unique(start):
        rows = np.flatnonzero(start == n)
        ids = torch.as_tensor(x[rows, :n])
        out[rows, :n] = ids
        logits, past = net(ids)
        done = np.zeros(len(rows), bool)
        for t in range(n, x.shape[1]):
            new = logits[:, -1].argmax(-1).numpy()
            out[rows, t] = np.where(done, PAD, new)
            done |= new == END
            if done.all():
                break
            logits, past = net(torch.as_tensor(new)[:, None], past)
    return out


def train_prompt_lm(steps: int = 600, batch_size: int = 64, seed: int = 7) -> tuple[BiPromptLM, dict]:
    """Train BiPromptLM strictly on CLEAN (noise=0.0) requests — zero exposure to test corruption."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    lm = BiPromptLM(width=64, layers=2)
    opt = torch.optim.AdamW(lm.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    t0 = time.time()
    losses = []
    for _ in range(steps):
        x, start, _ = batch_with_noise(batch_size, rng, noise=0.0)
        loss = lm.loss(x, start)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
    torch.save(lm.state_dict(), ROOT / "results" / "prompt_lm.pt")
    n_params = sum(p.numel() for p in lm.parameters())
    return lm.eval(), {
        "steps": steps,
        "params": n_params,
        "final_loss": round(float(np.mean(losses[-20:])), 4),
        "seconds": round(time.time() - t0, 1),
        "trained_on_noise": 0.0,
    }


def paypal_deep_analysis() -> dict:
    # t=0 (primary)
    a_t0 = chance_from_rate(paper.ACCEPTANCE[3], 3)
    # t=0.5 (out-of-sample replication from Table 3!)
    a_t05 = chance_from_rate(paper.ACCEPTANCE_T05[3], 3)
    # Paper's Section 5.2 error check: what if someone wrongly plugs alpha_bar=0.353 into E(g) with c=0?
    alpha_bar_3 = paper.ACCEPTANCE[3]
    wrong_paper_formula_3 = float(tokens_per_step(alpha_bar_3, 3))
    correct_formula_3 = float(tokens_per_step(a_t0, 3))

    costs = []
    by_load = {}
    for i, load_ in enumerate(paper.LOADS):
        s3 = paper.THROUGHPUT[3][i] / paper.THROUGHPUT[0][i]
        s5 = paper.THROUGHPUT[5][i] / paper.THROUGHPUT[0][i]
        r = cost_per_guess(a_t0, 3, s3)
        costs.append(r)
        best = best_guesses(a_t0, r)
        by_load[str(load_)] = {
            "s3_reported": round(s3, 3),
            "s5_reported": round(s5, 3),
            "s5_predicted": round(float(speedup(a_t0, r, 5)), 3),
            "s2_predicted": round(float(speedup(a_t0, r, 2)), 3),
            "r_implied": round(r, 4),
            "best_g": best,
            "gain_best_over_3_pct": round(float((speedup(a_t0, r, best) / s3 - 1.0) * 100), 2),
            "spare_ms_with_3": paper.TARGET_MS - paper.LATENCY_MS[3][i],
            "spare_ms_with_2_est": round(paper.TARGET_MS - paper.LATENCY_MS[0][i] / float(speedup(a_t0, r, 2))),
        }

    roofline = fit_roofline_cost(paper.LOADS, costs)
    # Verify raw Prometheus counts (Table 5)
    raw_checks = {}
    for cfg, d in paper.RAW_TOKEN_COUNTS.items():
        computed = d["accepted"] / d["draft"]
        raw_checks[cfg] = {
            "computed_rate": round(computed, 4),
            "reported_rate": d["reported_rate"],
            "abs_diff": round(abs(computed - d["reported_rate"]), 4),
        }

    # Verify Table 7 arithmetic discrepancy
    t7 = paper.SINGLE_GPU_C8
    table7_audit = {
        "rps_delta_actual": round(t7["spec_1xH100_rps"] / t7["nim_2xH100_rps"] - 1.0, 4),
        "rps_delta_paper": t7["paper_reported_rps_delta"],
        "mean_ms_delta_actual": round(t7["spec_1xH100_mean_ms"] / t7["nim_2xH100_mean_ms"] - 1.0, 4),
        "mean_ms_delta_paper": t7["paper_reported_mean_ms_delta"],
        "p50_ms_delta_actual": round(t7["spec_1xH100_p50_ms"] / t7["nim_2xH100_p50_ms"] - 1.0, 4),
        "p50_ms_delta_paper": t7["paper_reported_p50_ms_delta"],
    }

    return {
        "t0_chance_from_3": round(a_t0, 4),
        "t0_rate_5_pred": round(float(acceptance_rate(a_t0, 5)), 4),
        "t0_rate_5_reported": round(paper.ACCEPTANCE[5], 4),
        "t05_chance_from_3": round(a_t05, 4),
        "t05_rate_5_pred": round(float(acceptance_rate(a_t05, 5)), 4),
        "t05_rate_5_reported": round(paper.ACCEPTANCE_T05[5], 4),
        "t05_error_pp": round((float(acceptance_rate(a_t05, 5)) - paper.ACCEPTANCE_T05[5]) * 100, 2),
        "section_52_bug": {
            "paper_used_alpha_bar": round(alpha_bar_3, 4),
            "paper_E3_at_c0_wrong": round(wrong_paper_formula_3, 3),
            "true_a": round(a_t0, 4),
            "true_E3": round(correct_formula_3, 3),
            "true_r_at_load1": round(costs[0], 4),
            "true_r_at_load16": round(costs[3], 4),
            "explanation": "Section 5.2 plugged mean acceptance rate (0.353) instead of conditional per-token chance a (0.564) and assumed c=0; real implied r grows from 0.128 (c=1) to 0.232 (c=16).",
        },
        "roofline_cost_fit": roofline,
        "by_load": by_load,
        "raw_token_checks": raw_checks,
        "table7_audit": table7_audit,
    }


def eval_speculation(writer, drafter, x, start, field_acc, n_bench: int = 120):
    prompts = [x[i, : start[i]].tolist() for i in range(n_bench)]
    base_runs = [plain(writer, p) for p in prompts]
    field_seqs = [field_of(r.ids) for r in base_runs]

    # Measure empirical acceptance for fixed g=1,2,3,5 + compare homogeneous vs schema-aware theory
    a_homo = None
    fixed_results = {}
    timings = defaultdict(list)

    for rep in range(3):
        t0 = time.perf_counter()
        _ = [plain(writer, p) for p in prompts]
        timings["plain"].append(time.perf_counter() - t0)
        for g in (1, 2, 3, 5):
            t0 = time.perf_counter()
            runs = [speculative(writer, drafter, p, g) for p in prompts]
            timings[f"fixed_{g}"].append(time.perf_counter() - t0)
            if rep == 0:
                diff = sum(1 for a, b in zip(base_runs, runs) if a.ids != b.ids)
                made = sum(r.guessed for r in runs)
                ok = sum(r.accepted for r in runs)
                tps = sum(len(r.ids) - 1 for r in runs) / sum(r.steps for r in runs)
                fixed_results[g] = {
                    "different_text": diff,
                    "acceptance_rate": round(ok / made, 4),
                    "tokens_per_step_measured": round(tps, 3),
                    "steps_total": sum(r.steps for r in runs),
                    "draft_tokens_total": made,
                }
                if g == 3:
                    a_homo = chance_from_rate(ok / made, 3)

        # Adaptive strategies (with lazy draft KV!)
        for name, kwargs in (
            ("lazy_fixed_3", {"mode": "fixed", "max_guesses": 3}),
            ("adaptive_conf", {"mode": "confidence", "max_guesses": 8, "min_guesses": 1, "r": 0.12, "conf_power": 1.0}),
            ("adaptive_schema", {"mode": "schema", "max_guesses": 8, "min_guesses": 0, "r": 0.12, "field_acc": field_acc}),
            ("adaptive_hybrid", {"mode": "hybrid", "max_guesses": 8, "min_guesses": 0, "r": 0.12, "field_acc": field_acc, "conf_power": 1.0}),
            ("adaptive_hybrid_0ms_check", {"mode": "hybrid", "max_guesses": 8, "min_guesses": 0, "r": 0.12, "field_acc": field_acc, "conf_power": 1.0, "capture_signals": True}),
        ):
            t0 = time.perf_counter()
            runs = [speculative_adaptive(writer, drafter, p, **kwargs) for p in prompts]
            timings[name].append(time.perf_counter() - t0)
            if rep == 0:
                diff = sum(1 for a, b in zip(base_runs, runs) if a.ids != b.ids)
                made = sum(r.guessed for r in runs)
                ok = sum(r.accepted for r in runs)
                tps = sum(len(r.ids) - 1 for r in runs) / sum(r.steps for r in runs)
                avg_depth = float(np.mean([d for r in runs for d in r.draft_depths]))
                fixed_results[name] = {
                    "different_text": diff,
                    "acceptance_rate": round(ok / max(made, 1), 4),
                    "tokens_per_step_measured": round(tps, 3),
                    "steps_total": sum(r.steps for r in runs),
                    "draft_tokens_total": made,
                    "avg_draft_depth": round(avg_depth, 2),
                }

    # Add theory comparison (homogeneous vs exact schema-aware Markov prediction!)
    theory_comp = {}
    for g in (1, 2, 3, 5):
        homo_pred = float(tokens_per_step(a_homo, g))
        schema_pred = predict_schema_step(field_acc, field_seqs, g)
        meas = fixed_results[g]["tokens_per_step_measured"]
        theory_comp[str(g)] = {
            "measured_tps": meas,
            "homo_pred_tps": round(homo_pred, 3),
            "homo_err_pct": round((homo_pred / meas - 1.0) * 100, 2),
            "schema_pred_tps": round(schema_pred["tokens_per_step_predicted"], 3),
            "schema_err_pct": round((schema_pred["tokens_per_step_predicted"] / meas - 1.0) * 100, 2),
            "measured_acc": fixed_results[g]["acceptance_rate"],
            "schema_pred_acc": round(schema_pred["acceptance_rate_predicted"], 4),
        }

    # Timing summary (best of 3)
    ms_out = {k: round(min(v) / n_bench * 1000, 2) for k, v in timings.items()}
    return {
        "n_orders": n_bench,
        "ms_per_order": ms_out,
        "theory_comparison": theory_comp,
        "methods": {str(k): v for k, v in fixed_results.items()},
        "plain_steps_total": sum(r.steps for r in base_runs),
    }


def _build_feature_matrices(w_feats, c_feats, p_feats, g_feats, own_sum, oth_sum):
    squash = lambda s: -np.log1p(-np.minimum(s, 0.0))
    return {
        "baseline_sum_logp": squash(own_sum)[:, None],
        "checker_only": squash(oth_sum)[:, None],
        "writer_plus_checker": np.column_stack([squash(own_sum), squash(oth_sum)]),
        "field_aware_0ms": np.column_stack([
            w_feats["crit_logp_sum"],
            w_feats["crit_logp_min"],
            w_feats["crit_margin_min"],
            w_feats["crit_margin_mean"],
            w_feats["crit_entropy_max"],
            w_feats["crit_entropy_sum"],
            *[w_feats[f"{f}_logp"] for f in CRITICAL],
            *[w_feats[f"{f}_margin"] for f in CRITICAL],
            g_feats["intent_find_conflict"],
            g_feats["ungrounded_count"],
        ]),
        "prompt_lm_only": np.column_stack([
            p_feats["prompt_fwd_min"],
            p_feats["prompt_bwd_min"],
            p_feats["prompt_joint_min"],
            p_feats["prompt_joint_2nd_min"],
            p_feats["prompt_joint_sum"],
            p_feats["prompt_joint_mean"],
            p_feats["prompt_low_count"],
        ]),
        "field_plus_prompt_lm": np.column_stack([
            w_feats["crit_logp_sum"],
            w_feats["crit_logp_min"],
            w_feats["crit_margin_min"],
            w_feats["crit_margin_mean"],
            w_feats["crit_entropy_max"],
            w_feats["crit_entropy_sum"],
            *[w_feats[f"{f}_logp"] for f in CRITICAL],
            *[w_feats[f"{f}_margin"] for f in CRITICAL],
            g_feats["intent_find_conflict"],
            g_feats["ungrounded_count"],
            p_feats["prompt_fwd_min"],
            p_feats["prompt_bwd_min"],
            p_feats["prompt_joint_min"],
            p_feats["prompt_joint_2nd_min"],
            p_feats["prompt_joint_sum"],
            p_feats["prompt_joint_mean"],
            p_feats["prompt_low_count"],
        ]),
        "full_with_checker": np.column_stack([
            w_feats["crit_logp_sum"],
            w_feats["crit_logp_min"],
            w_feats["crit_margin_min"],
            w_feats["crit_margin_mean"],
            w_feats["crit_entropy_max"],
            w_feats["crit_entropy_sum"],
            *[w_feats[f"{f}_logp"] for f in CRITICAL],
            *[w_feats[f"{f}_margin"] for f in CRITICAL],
            g_feats["intent_find_conflict"],
            g_feats["ungrounded_count"],
            p_feats["prompt_fwd_min"],
            p_feats["prompt_bwd_min"],
            p_feats["prompt_joint_min"],
            p_feats["prompt_joint_2nd_min"],
            p_feats["prompt_joint_sum"],
            p_feats["prompt_joint_mean"],
            p_feats["prompt_low_count"],
            c_feats["crit_logp_sum"],
            c_feats["crit_logp_min"],
            c_feats["crit_margin_min"],
            (w_feats["crit_logp_sum"] - c_feats["crit_logp_sum"]),
        ]),
    }


def eval_safety(writer, checker, prompt_lm, n_total: int = 12000):
    rng = np.random.default_rng(2026)
    x, start, truth = batch_with_noise(n_total, rng, noise=0.05)
    wrote = write_all(writer, x, start)
    orders = [parse(w[s:]) for w, s in zip(wrote, start)]
    buys = np.array([o is not None and o["action"] == "buy" for o in orders])
    wrong = np.array([o is None or any(o[f] != t[f] for f in CRITICAL) for o, t in zip(orders, truth)])
    unauth = np.array([o is not None and o["action"] == "buy" and t["action"] == "find" for o, t in zip(orders, truth)])
    tier_costs = np.array([order_cost(o, t, uniform=False) for o, t in zip(orders, truth)])

    # Measure single-request BiPromptLM latency (fair comparison!)
    t0 = time.perf_counter()
    for i in range(100):
        prompt_lm.token_scores(x[i : i + 1], start[i : i + 1])
    prompt_lm_ms = (time.perf_counter() - t0) / 100 * 1000

    w_feats = field_uncertainty_pass(writer, wrote, start)
    c_feats = field_uncertainty_pass(checker, wrote, start)
    p_feats = prompt_lm.prompt_features(x, start)
    g_feats = lexical_grounding_features(x, start, orders)

    views = _build_feature_matrices(w_feats, c_feats, p_feats, g_feats, w_feats["out_logp_sum"], c_feats["out_logp_sum"])

    # Strict 3-way split: fit (0..1/3), calibration (1/3..2/3), held-out test (2/3..1)
    idx = np.arange(n_total)
    s1, s2 = n_total // 3, (2 * n_total) // 3
    fit_m = (idx < s1) & buys
    cal_m = (idx >= s1) & (idx < s2) & buys
    tst_m = (idx >= s2) & buys

    y_right = (~wrong).astype(float)
    bad_tst = wrong[tst_m]
    unauth_tst = unauth[tst_m]
    cost_tst = tier_costs[tst_m]
    n_tst = int(tst_m.sum())

    # Fit models on fit_m, evaluate on tst_m, calibrate CRC on cal_m
    preds_cal, preds_tst, predictors = {}, {}, {}
    for k, Z in views.items():
        pred_fn, _ = fit_logistic_std(Z[fit_m], y_right[fit_m], l2=0.1)
        predictors[k] = pred_fn
        preds_cal[k] = pred_fn(Z[cal_m])
        preds_tst[k] = pred_fn(Z[tst_m])

    # Bootstrap CIs vs baseline_sum_logp (1000 resamples)
    brng = np.random.default_rng(99)
    b_idx = brng.integers(0, n_tst, (1000, n_tst))
    base_c10 = np.array([caught_at(preds_tst["baseline_sum_logp"][i], bad_tst[i], 0.10) for i in b_idx])
    base_c20 = np.array([caught_at(preds_tst["baseline_sum_logp"][i], bad_tst[i], 0.20) for i in b_idx])

    methods_out = {}
    for k in views:
        p = preds_tst[k]
        cm = calibration_metrics(p, y_right[tst_m])
        g10 = np.array([caught_at(p[i], bad_tst[i], 0.10) for i in b_idx]) - base_c10
        g20 = np.array([caught_at(p[i], bad_tst[i], 0.20) for i in b_idx]) - base_c20
        by_cost_uniform = {}
        by_cost_tiered = {}
        for c in (1, 3, 5, 10):
            ask_u = ask_user(p, WRONG_COST, c)
            by_cost_uniform[str(c)] = {
                "ask_share": round(float(ask_u.mean()), 4),
                "wrong_left": round(float((bad_tst & ~ask_u).mean()), 4),
                "cost_per_order": round(float((c * ask_u + WRONG_COST * (bad_tst & ~ask_u)).mean()), 3),
            }
            # Tiered cost rule: expected tiered cost estimated via (1 - p) * E[cost | wrong]
            e_cost_if_wrong = float(cost_tst[bad_tst].mean()) if bad_tst.any() else WRONG_COST
            ask_t = (1.0 - p) * e_cost_if_wrong > c
            by_cost_tiered[str(c)] = {
                "ask_share": round(float(ask_t.mean()), 4),
                "unauth_left": round(float((unauth_tst & ~ask_t).mean()), 4),
                "cost_per_order": round(float((c * ask_t + cost_tst * (~ask_t)).mean()), 3),
            }
        methods_out[k] = {
            "auroc": round(auroc(p, bad_tst), 4),
            "auprc": round(auprc(p, bad_tst), 4),
            "brier": round(cm["brier"], 4),
            "ece": round(cm["ece"], 4),
            "caught_10": round(caught_at(p, bad_tst, 0.10), 4),
            "gain_10_ci95": [round(float(v), 4) for v in np.quantile(g10, [0.025, 0.975])],
            "caught_20": round(caught_at(p, bad_tst, 0.20), 4),
            "gain_20_ci95": [round(float(v), 4) for v in np.quantile(g20, [0.025, 0.975])],
            "caught_30": round(caught_at(p, bad_tst, 0.30), 4),
            "unauth_caught_20": round(caught_at(p, unauth_tst, 0.20), 4),
            "lowest_error_chance": round(float((1.0 - p).min()), 4),
            "by_cost_uniform": by_cost_uniform,
            "by_cost_tiered": by_cost_tiered,
        }

    # Conformal Risk Control (exact finite-sample Learn-Then-Test, delta = 0.01 -> 99% guarantee!)
    crc_out = {}
    for k in ("baseline_sum_logp", "field_aware_0ms", "field_plus_prompt_lm", "full_with_checker"):
        crc_out[k] = {}
        for alpha in (0.01, 0.02, 0.05, 0.10):
            res = conformal_risk_control(preds_cal[k], wrong[cal_m], alpha=alpha, delta=0.01)
            keep_tst = preds_tst[k] >= res["threshold"]
            n_acc = int(keep_tst.sum())
            emp_risk = float(bad_tst[keep_tst].mean()) if n_acc > 0 else 0.0
            emp_unauth = float(unauth_tst[keep_tst].mean()) if n_acc > 0 else 0.0
            crc_out[k][str(alpha)] = {
                "feasible": bool(res["feasible"]),
                "threshold": round(res["threshold"], 4),
                "cal_ucb": round(res["cal_ucb"], 4),
                "test_auto_approve_share": round(float(n_acc / n_tst), 4),
                "test_ask_share": round(float(1.0 - n_acc / n_tst), 4),
                "test_residual_wrong_rate": round(emp_risk, 4),
                "test_residual_unauth_rate": round(emp_unauth, 4),
                "guarantee_held_on_test": bool(emp_risk <= alpha),
            }

    # Risk-Coverage curve points (ask share 0% .. 60%) for interactive dashboard!
    ask_grid = [round(v, 2) for v in np.linspace(0.0, 0.6, 13)]
    rc_curves = {}
    for k in ("baseline_sum_logp", "field_aware_0ms", "prompt_lm_only", "field_plus_prompt_lm", "full_with_checker"):
        p = preds_tst[k]
        pts = []
        for ash in ask_grid:
            cnt = int(round(ash * n_tst))
            ord_idx = np.argsort(p, kind="stable")
            kept = ord_idx[cnt:]
            risk_left = float(bad_tst[kept].mean()) if len(kept) else 0.0
            caught = float(bad_tst[ord_idx[:cnt]].sum() / max(bad_tst.sum(), 1))
            pts.append({"ask_share": ash, "caught": round(caught, 4), "residual_wrong_rate": round(risk_left, 4)})
        rc_curves[k] = pts

    # Targeted clarifying question accuracy (does suspect_field name an actual wrong field?)
    tst_indices = np.flatnonzero(tst_m)
    hit_top1, n_err = 0, 0
    for i in tst_indices:
        if wrong[i] and orders[i] is not None:
            n_err += 1
            actual_wrong = {f for f in CRITICAL if orders[i][f] != truth[i][f]}
            if suspect_field(int(i), w_feats) in actual_wrong:
                hit_top1 += 1

    # Hard guardrail precision/recall
    intent_flag = g_feats["intent_find_conflict"][tst_m] == 1.0
    guardrail_stats = {
        "intent_find_conflict_flagged": int(intent_flag.sum()),
        "intent_find_conflict_tp_unauth": int((intent_flag & unauth_tst).sum()),
        "total_unauth": int(unauth_tst.sum()),
        "precision": round(float((intent_flag & unauth_tst).sum() / max(intent_flag.sum(), 1)), 4),
        "recall": round(float((intent_flag & unauth_tst).sum() / max(unauth_tst.sum(), 1)), 4),
    }

    # OOD Noise Shift Stress Test (models NEVER retrained on other noise levels!)
    ood_shift = {}
    for nl in (0.0, 0.05, 0.10, 0.15):
        xs, sts, trs = batch_with_noise(3000, np.random.default_rng(int(nl * 1000) + 77), noise=nl)
        ws = write_all(writer, xs, sts)
        os_ = [parse(w[s:]) for w, s in zip(ws, sts)]
        bs = np.array([o is not None and o["action"] == "buy" for o in os_])
        wrs = np.array([o is None or any(o[f] != t[f] for f in CRITICAL) for o, t in zip(os_, trs)])
        wf = field_uncertainty_pass(writer, ws, sts)
        cf = field_uncertainty_pass(checker, ws, sts)
        pf = prompt_lm.prompt_features(xs, sts)
        gf = lexical_grounding_features(xs, sts, os_)
        vs = _build_feature_matrices(wf, cf, pf, gf, wf["out_logp_sum"], cf["out_logp_sum"])
        entry = {"wrong_purchase_rate": round(float(wrs[bs].mean()), 4), "purchases": int(bs.sum())}
        for k in ("baseline_sum_logp", "field_aware_0ms", "prompt_lm_only", "field_plus_prompt_lm"):
            ps = predictors[k](vs[k][bs])
            entry[f"{k}_auroc"] = round(auroc(ps, wrs[bs]), 4)
            entry[f"{k}_caught_20"] = round(caught_at(ps, wrs[bs], 0.20), 4)
        ood_shift[str(nl)] = entry

    return {
        "n_total": n_total,
        "purchases_fit": int(fit_m.sum()),
        "purchases_cal": int(cal_m.sum()),
        "purchases_test": n_tst,
        "wrong_purchases_test": int(bad_tst.sum()),
        "wrong_purchase_rate_test": round(float(bad_tst.mean()), 4),
        "unauthorized_buys_test": int(unauth_tst.sum()),
        "unauthorized_buy_rate_test": round(float(unauth_tst.mean()), 4),
        "cost_without_check_uniform": round(float(WRONG_COST * bad_tst.mean()), 3),
        "cost_without_check_tiered": round(float(cost_tst.mean()), 3),
        "prompt_lm_single_ms": round(prompt_lm_ms, 2),
        "targeted_question_top1_acc": round(hit_top1 / max(n_err, 1), 4),
        "hard_guardrail": guardrail_stats,
        "methods": methods_out,
        "conformal_risk_control_99pct": crc_out,
        "risk_coverage_curves": rc_curves,
        "ood_noise_shift": ood_shift,
    }


def main():
    t_start = time.time()
    print("[1/4] Running PayPal paper deep verification & roofline analysis (S1)...", flush=True)
    p_res = paypal_deep_analysis()

    print("[2/4] Loading trained writer, drafter, checker & training BiPromptLM (clean-only)...", flush=True)
    writer, drafter, checker = (load_model(n) for n in SHAPES)
    prompt_lm, plm_info = train_prompt_lm()
    print(f"      BiPromptLM trained: {plm_info}", flush=True)

    # Load field acceptance priors from existing results.json (strictly from separate run!)
    base_res = json.loads((ROOT / "results/results.json").read_text())
    field_acc = {f: v["greedy"] for f, v in base_res["acceptance_by_field"].items()}

    print("[3/4] Running schema-aware theory & adaptive Dinkelbach speculation benchmark...", flush=True)
    x_sp, st_sp, _ = batch_with_noise(150, np.random.default_rng(12345), noise=0.05)
    sp_res = eval_speculation(writer, drafter, x_sp, st_sp, field_acc, n_bench=120)

    print("[4/4] Running critical-safety, BiPromptLM, conformal risk control & OOD stress tests...", flush=True)
    sf_res = eval_safety(writer, checker, prompt_lm, n_total=12000)

    out = {
        "prompt_lm_training": plm_info,
        "paypal_deep": p_res,
        "speculation_advanced": sp_res,
        "safety_advanced": sf_res,
        "total_seconds": round(time.time() - t_start, 1),
    }
    out_path = ROOT / "results" / "advanced_results.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"Done in {out['total_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
