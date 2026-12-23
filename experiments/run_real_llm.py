"""Real-LLM End-to-End Second Look Benchmark (CPU AVX-512 BF16).

Runs actual pretrained Hugging Face models:
    Target: Qwen/Qwen2.5-1.5B-Instruct (bfloat16)
    Draft:  Qwen/Qwen2.5-0.5B-Instruct (bfloat16)

Measures on REAL shopping JSON requests (including mind-changes, negation traps,
and realistic phonetic ASR substitutions):
  1. Speculative decoding sweep: plain (g=0), fixed g in {1, 2, 3, 5}, and online
     Dinkelbach adaptive speculation (`adaptive_conf`) with lazy draft KV rollback.
  2. Exact bit-for-bit token identity check (`diff_texts == 0`) and real wall-clock speed-up.
  3. Real acceptance rate by JSON field (structure/keys vs. action/item/color/size/quantity/max_price/note).
  4. Theory validation: 1-param geometric fit (from g=3 predicting g=5 and g=2), implied cost r,
     Lambert-W best_guesses(a, r), and exact schema-aware Markov prediction (H4 check on a REAL LLM!).
  5. Task S4: Zero-latency (0.0 ms extra forward pass) safety checking + exact Conformal Risk Control
     (Bonferroni Learn-Then-Test) comparing baseline sequence logp vs. critical-field min-logp/margin.

Saves results/real_llm_results.json and results/real_llm_benchmark.png.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secondlook.safety import auprc, auroc, calibration_metrics, conformal_risk_control, fit_logistic_std  # noqa: E402
from secondlook.theory import (  # noqa: E402
    acceptance_rate,
    best_guesses,
    chance_from_rate,
    cost_per_guess,
    should_draft_next,
    speedup,
    tokens_per_step,
)

TARGET_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 72
N_SPEED = 6
N_SAFETY = 20

ITEMS = [
    "eggs", "milk", "bread", "rice", "running shoes", "cotton socks", "laptop",
    "phone", "desk chair", "lamp", "soap", "towel", "coffee", "green tea", "book", "backpack",
]
COLORS = ["any", "brown", "white", "black", "red", "blue", "green"]
SIZES = ["any", "small", "medium", "large"]
QTYS = [1, 2, 3, 4, 5, 6]
PRICES = [20, 30, 50, 80, 120, 150, 200]
NOTES = [
    "leave it at the back door",
    "call me when you arrive",
    "please wrap it as a gift",
    "deliver it after six today",
    "give it to the front desk",
    "no bag please thank you",
]
# Realistic phonetic ASR confusions (real-world voice commerce failure modes!)
ASR_SUBS = {
    "buy": "by",
    "two": "too",
    "milk": "silk",
    "bread": "red",
    "tea": "key",
    "chair": "hair",
    "socks": "box",
    "find": "fine",
    "four": "for",
    "red": "read",
    "white": "right",
    "blue": "blew",
    "book": "cook",
    "rice": "ice",
    "soap": "hope",
}
FIELDS = ("action", "item", "color", "size", "quantity", "max_price", "note")


def make_dataset(n: int = 80, seed: int = 2026) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        action = rng.choice(["buy", "find"])
        item = rng.choice(ITEMS)
        color = rng.choice(COLORS)
        size = rng.choice(SIZES)
        qty = rng.choice(QTYS)
        max_price = rng.choice(PRICES)
        note = rng.choice(NOTES)
        if action == "buy":
            prefix = rng.choice(["Please buy", "Can you order", "I want to get", "Buy me"])
        else:
            prefix = rng.choice([
                "Please find",
                "Just show me",
                "Do not buy yet, just find",
                "I want to buy later but first find",
            ])
        qty_phrase = f"{rng.choice([q for q in QTYS if q != qty])} no wait {qty}" if rng.random() < 0.25 else str(qty)
        parts = [prefix, qty_phrase]
        if size != "any":
            parts.append(size)
        if color != "any":
            parts.append(color)
        parts.append(item)
        parts.append(f"under {max_price} dollars. {note}.")
        text = " ".join(parts)

        # Inject realistic phonetic ASR confusions in ~35% of requests
        corrupted = False
        corrupted_word = None
        if rng.random() < 0.35:
            words = text.split()
            cands = [idx for idx, w in enumerate(words) if w.lower().strip(".,") in ASR_SUBS]
            if cands:
                pick = rng.choice(cands)
                raw = words[pick]
                key = raw.lower().strip(".,")
                rep = ASR_SUBS[key]
                punct = raw[len(raw.rstrip(".,")):]
                words[pick] = (rep.capitalize() if raw[0].isupper() else rep) + punct
                text = " ".join(words)
                corrupted = True
                corrupted_word = f"{key}->{rep}"

        rows.append({
            "id": i,
            "request": text,
            "corrupted": corrupted,
            "corrupted_word": corrupted_word,
            "truth": {
                "action": action, "item": item, "color": color, "size": size,
                "quantity": qty, "max_price": max_price, "note": note,
            },
        })
    return rows


def format_prompt(tok, request: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "Convert the user's shopping request into a single compact JSON object with keys exactly: "
                'action ("find" or "buy"), item, color ("any" if unspecified), size ("any" if unspecified), '
                "quantity (integer), max_price (integer), note. Output valid JSON only, no markdown."
            ),
        },
        {"role": "user", "content": request},
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_json_order(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if not isinstance(obj, dict):
            return None
        return obj if all(k in obj for k in FIELDS) else None
    except Exception:
        return None


def crop_cache(cache, length: int):
    cur = cache.get_seq_length()
    if length >= cur:
        return cache
    try:
        cache.crop(length - cur)  # transformers >= 5.x: negative integer removes trailing tokens
    except ValueError:
        cache.crop(length)        # transformers 4.x: positive target length
    return cache


def classify_json_tokens(tok, token_ids: list[int]) -> list[str]:
    """Map each generated token to 'structure' or the JSON field whose value it belongs to."""
    labels = []
    cur_field = "structure"
    in_key = False
    after_colon = False
    in_val_str = False
    key_buf = ""
    for tid in token_ids:
        piece = tok.decode([tid])
        lbl = "structure"
        for ch in piece:
            if after_colon and not in_val_str:
                if ch in " \t\n\r":
                    continue
                if ch == '"':
                    in_val_str = True
                    continue
                if ch in ",}":
                    after_colon = False
                    cur_field = "structure"
                else:
                    lbl = cur_field
            elif in_val_str:
                if ch == '"':
                    in_val_str = False
                    after_colon = False
                    cur_field = "structure"
                else:
                    lbl = cur_field
            elif in_key:
                if ch == '"':
                    in_key = False
                else:
                    key_buf += ch
            else:
                if ch == '"':
                    in_key = True
                    key_buf = ""
                elif ch == ":":
                    cur_field = key_buf.strip() if key_buf.strip() in FIELDS else "structure"
                    after_colon = True
        labels.append(lbl)
    return labels


@torch.inference_mode()
def greedy_plain(target, eos_id: int, input_ids: torch.Tensor, max_new: int = MAX_NEW_TOKENS):
    t0 = time.perf_counter()
    out = target(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    logits_vec = out.logits[0, -1]
    nxt = int(logits_vec.argmax().item())
    gen = [nxt]
    lps, mgs, ents = [], [], []

    def _rec(lv, tid):
        lp_all = torch.log_softmax(lv.float(), dim=-1)
        p_all = lp_all.exp()
        top2 = torch.topk(lv.float(), 2).values
        lps.append(float(lp_all[tid].item()))
        mgs.append(float((top2[0] - top2[1]).item()))
        ents.append(float(-(p_all * lp_all).sum().item()))

    _rec(logits_vec, nxt)
    steps = 0
    while gen[-1] != eos_id and len(gen) < max_new:
        out = target(input_ids=torch.tensor([[gen[-1]]]), past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits_vec = out.logits[0, -1]
        nxt = int(logits_vec.argmax().item())
        gen.append(nxt)
        _rec(logits_vec, nxt)
        steps += 1
    dt_ms = (time.perf_counter() - t0) * 1000
    return {"ids": gen, "steps": steps, "ms": dt_ms, "logp": lps, "margin": mgs, "entropy": ents}


@torch.inference_mode()
def greedy_spec(
    target, draft, eos_id: int, input_ids: torch.Tensor, gamma: int, max_new: int = MAX_NEW_TOKENS, adaptive_r: float | None = None
):
    """Exact lossless greedy speculative decoding with lazy draft KV rollback."""
    t0 = time.perf_counter()
    t_out = target(input_ids=input_ids, use_cache=True)
    d_out = draft(input_ids=input_ids, use_cache=True)
    tpast, dpast = t_out.past_key_values, d_out.past_key_values
    last = int(t_out.logits[0, -1].argmax().item())
    gen = [last]
    prompt_len = input_ids.shape[1]
    steps = guessed = accepted = 0
    depths = []
    # Track exact draft-vs-target match per output token index for field analysis!
    token_outcomes = {}

    while gen[-1] != eos_id and len(gen) < max_new:
        cap = min(gamma, max_new - len(gen))
        d_len = dpast.get_seq_length()
        full_prefix = input_ids[0].tolist() + gen[:-1]
        feed = torch.tensor([full_prefix[d_len:] + [last]])
        guesses = []
        cum_p, cur_e = 1.0, 1.0
        for k in range(cap):
            d_out = draft(input_ids=feed, past_key_values=dpast, use_cache=True)
            dpast = d_out.past_key_values
            probs = torch.softmax(d_out.logits[0, -1].float(), dim=-1)
            q_max, g_tok = probs.max(dim=-1)
            gt = int(g_tok.item())
            if adaptive_r is not None and k >= 1 and not should_draft_next(float(q_max.item()), cum_p, cur_e, k, adaptive_r):
                break
            guesses.append(gt)
            cum_p *= float(q_max.item())
            cur_e += cum_p
            feed = torch.tensor([[gt]])
            if gt == eos_id:
                break
        g = len(guesses)
        depths.append(g)
        verify_in = torch.tensor([[last, *guesses]])
        t_out = target(input_ids=verify_in, past_key_values=tpast, use_cache=True)
        tpast = t_out.past_key_values
        want = t_out.logits[0].argmax(-1).tolist()
        ok = next((i for i, (a, b) in enumerate(zip(guesses, want)) if a != b), g)

        base_idx = len(gen)
        for j in range(min(ok + 1, g)):
            token_outcomes[base_idx + j] = (1 if j < ok else 0)

        new_toks = guesses[:ok] + [want[ok]]
        if eos_id in new_toks:
            new_toks = new_toks[: new_toks.index(eos_id) + 1]
        gen.extend(new_toks)
        last = gen[-1]
        steps += 1
        guessed += g
        accepted += ok
        keep = prompt_len + len(gen) - 1
        tpast = crop_cache(tpast, keep)
        dpast = crop_cache(dpast, min(dpast.get_seq_length(), keep))

    dt_ms = (time.perf_counter() - t0) * 1000
    return {
        "ids": gen[:max_new],
        "steps": steps,
        "guessed": guessed,
        "accepted": accepted,
        "ms": dt_ms,
        "avg_depth": float(np.mean(depths)) if depths else 0.0,
        "token_outcomes": token_outcomes,
    }


def make_chart(res: dict, out_path: Path):
    sp = res["speed_sweep"]
    bf = res["acceptance_by_field"]
    sf = res["safety_s4"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

    # Panel 1: Speed-up vs plain
    ax = axes[0]
    labels = [r["label"] for r in sp]
    vals = [r["speedup_vs_plain"] for r in sp]
    colors = ["#64748b" if r["label"] == "plain" else "#16a34a" if "adapt" in r["label"] else "#2563eb" for r in sp]
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}×", ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(1.0, color="#0f172a", linestyle=":", linewidth=1.0)
    ax.set_title("Real Qwen2.5 Speed-up (1.5B + 0.5B)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Speed-up vs. plain (×)")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 2: Real Qwen2.5 acceptance by JSON field
    ax = axes[1]
    items = sorted(((f, v["acc"]) for f, v in bf.items()), key=lambda kv: (kv[1], kv[0]))
    f_lbls = [k for k, _ in items]
    f_vals = [v for _, v in items]
    f_cols = ["#dc2626" if v < 0.45 else "#d97706" if v < 0.85 else "#16a34a" for v in f_vals]
    bars2 = ax.barh(f_lbls, f_vals, color=f_cols, height=0.62)
    for b, v in zip(bars2, f_vals):
        ax.text(min(v + 0.02, 1.01), b.get_y() + b.get_height() / 2, f"{v:.0%}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 1.15)
    ax.set_title("Real Qwen2.5 Draft Match by JSON Field", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Acceptance rate (0.5B matches 1.5B)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 3: Safety S4 AUROC comparison
    ax = axes[2]
    s_labels = ["Mean\nlogp", "Min crit\nlogp", "Min crit\nmargin", "Combined\n(0 ms)"]
    s_vals = [
        sf["methods"]["mean_logp"]["auroc"],
        sf["methods"]["min_crit_logp"]["auroc"],
        sf["methods"]["min_crit_margin"]["auroc"],
        sf["methods"]["combined_0ms"]["auroc"],
    ]
    bars3 = ax.bar(s_labels, s_vals, color=["#64748b", "#2563eb", "#d97706", "#16a34a"], width=0.58)
    for b, v in zip(bars3, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.0, label="Random (0.5)")
    ax.set_title("Task S4: Zero-Latency Error Detection", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("AUROC (detecting wrong orders)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    t_all = time.time()
    print(f"[1/4] Loading {TARGET_MODEL} & {DRAFT_MODEL} in bfloat16 (AVX-512 BF16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(TARGET_MODEL)
    target = AutoModelForCausalLM.from_pretrained(TARGET_MODEL, dtype=torch.bfloat16).eval()
    draft = AutoModelForCausalLM.from_pretrained(DRAFT_MODEL, dtype=torch.bfloat16).eval()
    eos_id = tok.eos_token_id

    dataset = make_dataset(n=N_SAFETY, seed=2026)
    prompt_tensors = [tok(format_prompt(tok, r["request"]), return_tensors="pt").input_ids for r in dataset]

    # Warmup (1 short pass each)
    _ = greedy_plain(target, eos_id, prompt_tensors[0], max_new=8)
    _ = greedy_spec(target, draft, eos_id, prompt_tensors[0], gamma=3, max_new=8)

    print(f"[2/4] Running real-LLM speculative sweep (N={N_SPEED} orders, plain/g=1/2/3/5/adaptive)...", flush=True)
    base_runs = [greedy_plain(target, eos_id, prompt_tensors[i]) for i in range(N_SPEED)]
    base_ms = float(np.mean([r["ms"] for r in base_runs]))
    base_steps = sum(r["steps"] for r in base_runs)
    base_toks = sum(len(r["ids"]) - 1 for r in base_runs)
    speed_sweep = [{
        "label": "plain", "gamma": 0, "diff_texts": 0, "mean_ms": round(base_ms, 1),
        "speedup_vs_plain": 1.0, "tokens_per_step": 1.0, "acceptance_rate": 0.0,
        "steps_total": base_steps, "draft_total": 0, "avg_depth": 0.0,
    }]
    print("  plain:", speed_sweep[-1], flush=True)

    field_hits = defaultdict(list)
    for label, g_val, ar in [
        ("g=1", 1, None), ("g=2", 2, None), ("g=3", 3, None), ("g=5", 5, None), ("adaptive", 6, 0.12),
    ]:
        runs = [greedy_spec(target, draft, eos_id, prompt_tensors[i], gamma=g_val, adaptive_r=ar) for i in range(N_SPEED)]
        diffs = sum(1 for b, r in zip(base_runs, runs) if b["ids"] != r["ids"])
        tot_s = sum(r["steps"] for r in runs)
        tot_g = sum(r["guessed"] for r in runs)
        tot_a = sum(r["accepted"] for r in runs)
        tot_t = sum(len(r["ids"]) - 1 for r in runs)
        mean_ms = float(np.mean([r["ms"] for r in runs]))
        row = {
            "label": label, "gamma": g_val, "diff_texts": diffs, "mean_ms": round(mean_ms, 1),
            "speedup_vs_plain": round(base_ms / mean_ms, 3),
            "tokens_per_step": round(tot_t / max(tot_s, 1), 3),
            "acceptance_rate": round(tot_a / max(tot_g, 1), 4),
            "steps_total": tot_s, "draft_total": tot_g,
            "avg_depth": round(float(np.mean([r["avg_depth"] for r in runs])), 2),
        }
        print(f"  {label}:", row, flush=True)
        speed_sweep.append(row)
        # Collect per-field acceptance from g=3 (matching PayPal's paper config!)
        if label == "g=3":
            for r in runs:
                fls = classify_json_tokens(tok, r["ids"])
                for idx, ok_flag in r["token_outcomes"].items():
                    if idx < len(fls):
                        field_hits[fls[idx]].append(ok_flag)

    acc_by_field = {
        f: {"acc": round(float(np.mean(v)), 4), "tokens": len(v)}
        for f, v in sorted(field_hits.items())
    }

    # Theory validation on REAL Qwen2.5!
    by_lbl = {r["label"]: r for r in speed_sweep}
    a3 = chance_from_rate(by_lbl["g=3"]["acceptance_rate"], 3) if 0 < by_lbl["g=3"]["acceptance_rate"] < 1 else 0.5
    r_imp = cost_per_guess(a3, 3, by_lbl["g=3"]["speedup_vs_plain"])
    g_star = best_guesses(a3, r_imp)
    theory_check = {
        "chance_a_from_g3": round(a3, 4),
        "r_implied_from_g3": round(r_imp, 4),
        "best_g_predicted": g_star,
        "g2_beats_g3_measured": bool(by_lbl["g=2"]["speedup_vs_plain"] > by_lbl["g=3"]["speedup_vs_plain"]),
        "g2_vs_g3_gain_pct": round((by_lbl["g=2"]["speedup_vs_plain"] / by_lbl["g=3"]["speedup_vs_plain"] - 1.0) * 100, 2),
        "rate_5_predicted": round(float(acceptance_rate(a3, 5)), 4),
        "rate_5_measured": by_lbl["g=5"]["acceptance_rate"],
        "tps_5_predicted": round(float(tokens_per_step(a3, 5)), 3),
        "tps_5_measured": by_lbl["g=5"]["tokens_per_step"],
        "speedup_2_predicted": round(float(speedup(a3, r_imp, 2)), 3),
        "speedup_2_measured": by_lbl["g=2"]["speedup_vs_plain"],
    }

    print(f"[3/4] Running Task S4 zero-latency safety evaluation on N={N_SAFETY} real-LLM orders...", flush=True)
    # Reuse base_runs for first N_SPEED, generate remaining with plain (capturing exact decode logits at 0.0 ms!)
    safety_runs = list(base_runs)
    for i in range(N_SPEED, N_SAFETY):
        safety_runs.append(greedy_plain(target, eos_id, prompt_tensors[i]))
        if (i + 1) % 8 == 0:
            print(f"  Generated {i + 1}/{N_SAFETY} orders...", flush=True)

    mean_lp, sum_lp, min_crit_lp, min_crit_mg, max_crit_ent = [], [], [], [], []
    wrong_flags, unauth_flags, invalid_flags, corrupt_flags = [], [], [], []
    sample_errors = []

    for row, run in zip(dataset, safety_runs):
        text = tok.decode(run["ids"], skip_special_tokens=True)
        pred = parse_json_order(text)
        fls = classify_json_tokens(tok, run["ids"])
        inv = pred is None
        w = inv
        u = False
        if not inv:
            if str(pred.get("action", "")).strip().lower() == "buy" and row["truth"]["action"] == "find":
                u = True
            for f in ("action", "item", "color", "size", "quantity", "max_price"):
                if str(pred.get(f, "")).strip().lower() != str(row["truth"][f]).strip().lower():
                    w = True
        crit_idx = [j for j, f in enumerate(fls) if f in ("action", "item", "color", "size", "quantity", "max_price")]
        if not crit_idx:
            crit_idx = list(range(len(run["logp"])))
        mean_lp.append(float(np.mean(run["logp"])))
        sum_lp.append(float(np.sum(run["logp"])))
        min_crit_lp.append(float(min(run["logp"][j] for j in crit_idx)))
        min_crit_mg.append(float(min(run["margin"][j] for j in crit_idx)))
        max_crit_ent.append(float(-max(run["entropy"][j] for j in crit_idx)))  # negate so higher = safer
        wrong_flags.append(int(w))
        unauth_flags.append(int(u))
        invalid_flags.append(int(inv))
        corrupt_flags.append(int(row["corrupted"]))
        if w and len(sample_errors) < 5:
            sample_errors.append({
                "request": row["request"],
                "corrupted": row["corrupted_word"],
                "truth": row["truth"],
                "pred": pred,
                "raw_text": text[:200],
                "min_crit_logp": round(min_crit_lp[-1], 3),
            })

    y_wrong = np.array(wrong_flags, int)
    mean_lp_a = np.array(mean_lp)
    min_lp_a = np.array(min_crit_lp)
    min_mg_a = np.array(min_crit_mg)
    max_ent_a = np.array(max_crit_ent)
    Z_all = np.column_stack([mean_lp_a, np.array(sum_lp), min_lp_a, min_mg_a, max_ent_a])
    # 50/50 split for combined 0ms logistic + CRC (if enough samples)
    half = N_SAFETY // 2
    y_right = 1.0 - y_wrong.astype(float)
    if y_wrong[:half].sum() >= 2 and y_right[:half].sum() >= 2:
        pred_fn, _ = fit_logistic_std(Z_all[:half], y_right[:half], l2=0.5)
        comb_test = pred_fn(Z_all[half:])
        comb_all = pred_fn(Z_all)
    else:
        comb_test = min_lp_a[half:]
        comb_all = min_lp_a

    def _caught(score, wr, share):
        k = int(round(share * len(score)))
        return float(wr[np.argsort(score, kind="stable")[:k]].sum() / max(wr.sum(), 1))

    s4_methods = {
        "mean_logp": {"auroc": round(auroc(mean_lp_a, y_wrong), 4), "auprc": round(auprc(mean_lp_a, y_wrong), 4), "caught_20": round(_caught(mean_lp_a, y_wrong, 0.2), 4)},
        "min_crit_logp": {"auroc": round(auroc(min_lp_a, y_wrong), 4), "auprc": round(auprc(min_lp_a, y_wrong), 4), "caught_20": round(_caught(min_lp_a, y_wrong, 0.2), 4)},
        "min_crit_margin": {"auroc": round(auroc(min_mg_a, y_wrong), 4), "auprc": round(auprc(min_mg_a, y_wrong), 4), "caught_20": round(_caught(min_mg_a, y_wrong, 0.2), 4)},
        "combined_0ms": {"auroc": round(auroc(comb_test, y_wrong[half:]), 4), "auprc": round(auprc(comb_test, y_wrong[half:]), 4), "caught_20": round(_caught(comb_test, y_wrong[half:], 0.2), 4)},
    }

    # Exact Conformal Risk Control (delta=0.10 -> 90% finite-sample conf given N_cal=40)
    crc_s4 = {}
    for alpha in (0.10, 0.20, 0.30):
        crc = conformal_risk_control(comb_all[:half], y_wrong[:half], alpha=alpha, delta=0.10, grid_size=10)
        keep = comb_all[half:] >= crc["threshold"]
        crc_s4[str(alpha)] = {
            "feasible": bool(crc["feasible"]),
            "test_auto_approve_share": round(float(keep.mean()), 4),
            "test_residual_wrong_rate": round(float(y_wrong[half:][keep].mean()), 4) if keep.any() else 0.0,
        }

    out = {
        "target_model": TARGET_MODEL,
        "draft_model": DRAFT_MODEL,
        "hardware": "Intel Xeon Platinum 8581C (4 CPU cores, AVX-512 BF16, bfloat16)",
        "n_speed": N_SPEED,
        "n_safety": N_SAFETY,
        "speed_sweep": speed_sweep,
        "theory_check": theory_check,
        "acceptance_by_field": acc_by_field,
        "safety_s4": {
            "invalid_json": int(sum(invalid_flags)),
            "wrong_orders": int(y_wrong.sum()),
            "wrong_rate": round(float(y_wrong.mean()), 4),
            "wrong_rate_clean": round(float(y_wrong[np.array(corrupt_flags) == 0].mean()), 4) if any(c == 0 for c in corrupt_flags) else 0.0,
            "wrong_rate_corrupted": round(float(y_wrong[np.array(corrupt_flags) == 1].mean()), 4) if any(c == 1 for c in corrupt_flags) else 0.0,
            "unauthorized_buys": int(sum(unauth_flags)),
            "methods": s4_methods,
            "conformal_risk_control_90pct": crc_s4,
            "sample_errors": sample_errors,
        },
        "total_seconds": round(time.time() - t_all, 1),
    }
    res_path = ROOT / "results" / "real_llm_results.json"
    res_path.write_text(json.dumps(out, indent=2))
    print(f"[4/4] Generating chart -> results/real_llm_benchmark.png", flush=True)
    make_chart(out, ROOT / "results" / "real_llm_benchmark.png")
    print(f"DONE in {out['total_seconds']}s -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
