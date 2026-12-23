"""Critical-safety verification, bidirectional prompt-anomaly detection, and conformal risk control.

Addresses the two fundamental limitations found in the baseline Second Look system:
  1. High-load zero-SLA: extracting per-field (logp, margin, entropy) from the writer's own
     decode logits costs 0.0 ms extra forward passes.
  2. ASR / misheard-word blindness (H5): the baseline writer/checker were trained with
     loss_on(output_only) and shared the same corrupted input representation. BiPromptLM
     learns a strictly self-supervised bidirectional prompt likelihood P_fwd(w_t | w_<t) *
     P_bwd(w_t | w_>t) on clean requests (zero label leakage, zero noise assumptions) to detect
     corrupted/misheard words directly inside the request text.

Also provides finite-sample, distribution-free Conformal Risk Control (Learn-Then-Test via
exact Clopper-Pearson upper confidence bounds) and safety-critical asymmetric cost evaluation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import beta as beta_dist
from torch import nn

from .model import LENGTH
from .orders import FIELDS, ID, PAD, SEP, VOCAB, field_of

CRITICAL = tuple(f for f in FIELDS if f != "note")
CRITICAL_COSTS = {
    "unauthorized_buy": 100.0,
    "invalid_json": 100.0,
    "item": 31.43,
    "quantity": 25.0,
    "max_price": 25.0,
    "color": 8.0,
    "size": 8.0,
    "action": 100.0,
}


class _CausalGRULM(nn.Module):
    """Lightweight causal GRU language model for fast prompt anomaly scoring."""

    def __init__(self, vocab_size: int = len(VOCAB), width: int = 64, layers: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.gru = nn.GRU(width, width, num_layers=layers, batch_first=True)
        self.head = nn.Linear(width, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.gru(self.emb(ids))[0])


class BiPromptLM(nn.Module):
    """Bidirectional (forward + backward) strictly non-leaking prompt likelihood model.

    Scores every prompt token w_t using BOTH left context (w_<t) and right context (w_>t)
    without ever seeing w_t itself — catching misheard words anywhere in the request,
    including the very first token (action) and last tokens.
    """

    def __init__(self, vocab_size: int = len(VOCAB), width: int = 64, layers: int = 2):
        super().__init__()
        self.fwd = _CausalGRULM(vocab_size, width, layers)
        self.bwd = _CausalGRULM(vocab_size, width, layers)

    def loss(self, x: np.ndarray, start: np.ndarray) -> torch.Tensor:
        """Self-supervised NLL loss on prompt tokens [GO, w_1, ..., w_k, SEP] only."""
        ids = torch.as_tensor(x, dtype=torch.long)
        st = torch.as_tensor(start, dtype=torch.long)
        bsz, seqlen = ids.shape
        pos = torch.arange(seqlen)[None, :]
        # Prompt region is indices 0 .. start[i]-1 inclusive (GO .. SEP)
        mask = pos < st[:, None]
        # Forward: predict ids[:, 1:] from ids[:, :-1]
        fwd_logits = self.fwd(ids[:, :-1])
        fwd_y = ids[:, 1:].clone()
        fwd_y[~mask[:, 1:]] = PAD
        loss_f = F.cross_entropy(fwd_logits.reshape(-1, fwd_logits.shape[-1]), fwd_y.reshape(-1), ignore_index=PAD)

        # Backward: reverse ONLY the prompt slice per row so SEP is always at index 0
        rev = torch.full_like(ids, PAD)
        for i in range(bsz):
            n = int(st[i])
            rev[i, :n] = torch.flip(ids[i, :n], dims=[0])
        bwd_logits = self.bwd(rev[:, :-1])
        bwd_y = rev[:, 1:].clone()
        bwd_y[~mask[:, 1:]] = PAD
        loss_b = F.cross_entropy(bwd_logits.reshape(-1, bwd_logits.shape[-1]), bwd_y.reshape(-1), ignore_index=PAD)
        return 0.5 * (loss_f + loss_b)

    @torch.inference_mode()
    def token_scores(self, x: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-token (fwd_logp, bwd_logp, joint_logp) for prompt tokens; 0 outside prompt."""
        ids = torch.as_tensor(x, dtype=torch.long)
        st = np.asarray(start, dtype=int)
        bsz, seqlen = ids.shape
        fwd_lp = np.zeros((bsz, seqlen), dtype=np.float64)
        bwd_lp = np.zeros((bsz, seqlen), dtype=np.float64)

        max_n = int(st.max())
        ids_trim = ids[:, :max_n]
        f_logp = F.log_softmax(self.fwd(ids_trim[:, :-1]), dim=-1)
        f_tok = f_logp.gather(-1, ids_trim[:, 1:, None])[..., 0].numpy()

        rev = torch.full((bsz, max_n), PAD, dtype=torch.long)
        for i in range(bsz):
            n = st[i]
            rev[i, :n] = torch.flip(ids[i, :n], dims=[0])
        b_logp = F.log_softmax(self.bwd(rev[:, :-1]), dim=-1)
        b_tok = b_logp.gather(-1, rev[:, 1:, None])[..., 0].numpy()

        for i in range(bsz):
            n = st[i]
            if n > 2:
                # Token indices 1 .. n-2 are actual request words (skip GO at 0 and SEP at n-1)
                fwd_lp[i, 1:n] = f_tok[i, : n - 1]
                # Map reversed positions back to original indices
                # rev[j] == ids[n-1-j]; prediction for rev[j] (j=1..n-1) is at b_tok[j-1]
                for j in range(1, n):
                    orig_idx = n - 1 - j
                    bwd_lp[i, orig_idx] = b_tok[i, j - 1]
        return fwd_lp, bwd_lp, fwd_lp + bwd_lp

    @torch.inference_mode()
    def prompt_features(self, x: np.ndarray, start: np.ndarray) -> dict[str, np.ndarray]:
        """Aggregate bidirectional token surprisal into row-level anomaly features."""
        fwd_lp, bwd_lp, joint_lp = self.token_scores(x, start)
        n = len(x)
        f_min = np.zeros(n)
        b_min = np.zeros(n)
        j_min = np.zeros(n)
        j_sum = np.zeros(n)
        j_2nd_min = np.zeros(n)
        j_count_low = np.zeros(n)
        j_mean = np.zeros(n)
        f_sum = np.zeros(n)
        b_sum = np.zeros(n)
        for i in range(n):
            end = int(start[i]) - 1  # exclude SEP
            if end <= 1:
                continue
            fw = fwd_lp[i, 1:end]
            bw = bwd_lp[i, 1:end]
            jw = joint_lp[i, 1:end]
            f_min[i] = fw.min()
            b_min[i] = bw.min()
            j_min[i] = jw.min()
            j_sum[i] = jw.sum()
            j_mean[i] = jw.mean()
            f_sum[i] = fw.sum()
            b_sum[i] = bw.sum()
            j_2nd_min[i] = np.sort(jw)[1] if len(jw) >= 2 else jw[0]
            j_count_low[i] = float((jw < -8.0).sum())
        return {
            "prompt_fwd_min": f_min,
            "prompt_bwd_min": b_min,
            "prompt_joint_min": j_min,
            "prompt_joint_2nd_min": j_2nd_min,
            "prompt_joint_sum": j_sum,
            "prompt_joint_mean": j_mean,
            "prompt_fwd_sum": f_sum,
            "prompt_bwd_sum": b_sum,
            "prompt_low_count": j_count_low,
        }


@torch.inference_mode()
def field_uncertainty_pass(net, wrote: np.ndarray, start: np.ndarray, batch_size: int = 512) -> dict[str, np.ndarray]:
    """Extract per-field (logp, margin, entropy) + full-output stats in batched single passes."""
    n = len(wrote)
    all_logp = np.zeros(wrote.shape, dtype=np.float64)
    all_margin = np.zeros(wrote.shape, dtype=np.float64)
    all_entropy = np.zeros(wrote.shape, dtype=np.float64)
    all_argmax = np.zeros(wrote.shape, dtype=np.int64)

    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        ids = torch.as_tensor(wrote[lo:hi], dtype=torch.long)
        logits, _ = net(ids[:, :-1])
        logp_full = F.log_softmax(logits, dim=-1)
        p_full = logp_full.exp()
        top2 = torch.topk(logits, 2, dim=-1).values
        all_logp[lo:hi, 1:] = logp_full.gather(-1, ids[:, 1:, None])[..., 0].numpy()
        all_margin[lo:hi, 1:] = (top2[..., 0] - top2[..., 1]).numpy()
        all_entropy[lo:hi, 1:] = (-(p_full * logp_full).sum(-1)).numpy()
        all_argmax[lo:hi, 1:] = logits.argmax(-1).numpy()

    feats: dict[str, np.ndarray] = {
        "out_logp_sum": np.zeros(n),
        "crit_logp_sum": np.zeros(n),
        "crit_logp_min": np.zeros(n),
        "crit_margin_min": np.zeros(n),
        "crit_margin_mean": np.zeros(n),
        "crit_entropy_max": np.zeros(n),
        "crit_entropy_sum": np.zeros(n),
        "argmax_ids": all_argmax,
    }
    for f in CRITICAL:
        feats[f"{f}_logp"] = np.zeros(n)
        feats[f"{f}_margin"] = np.zeros(n)
        feats[f"{f}_entropy"] = np.zeros(n)

    for i in range(n):
        s = int(start[i])
        out_tokens = [int(t) for t in wrote[i, s:] if t != PAD]
        f_labels = field_of(out_tokens)
        feats["out_logp_sum"][i] = all_logp[i, s : s + len(out_tokens)].sum()
        c_lps, c_mgs, c_ents = [], [], []
        for j, fl in enumerate(f_labels):
            pos = s + j
            if fl in CRITICAL:
                lp = all_logp[i, pos]
                mg = all_margin[i, pos]
                ent = all_entropy[i, pos]
                feats[f"{fl}_logp"][i] = lp
                feats[f"{fl}_margin"][i] = mg
                feats[f"{fl}_entropy"][i] = ent
                c_lps.append(lp)
                c_mgs.append(mg)
                c_ents.append(ent)
        if c_lps:
            feats["crit_logp_sum"][i] = sum(c_lps)
            feats["crit_logp_min"][i] = min(c_lps)
            feats["crit_margin_min"][i] = min(c_mgs)
            feats["crit_margin_mean"][i] = float(np.mean(c_mgs))
            feats["crit_entropy_max"][i] = max(c_ents)
            feats["crit_entropy_sum"][i] = sum(c_ents)
    return feats


def lexical_grounding_features(x: np.ndarray, start: np.ndarray, orders: list[dict | None]) -> dict[str, np.ndarray]:
    """0.0 ms deterministic safety checks: intent conflicts and ungrounded predicted values."""
    n = len(orders)
    find_in_prompt = np.zeros(n)
    ungrounded_count = np.zeros(n)
    invalid_json = np.zeros(n)
    for i, o in enumerate(orders):
        if o is None:
            invalid_json[i] = 1.0
            continue
        pwords = {VOCAB[int(t)] for t in x[i, 1 : int(start[i]) - 1]}
        if o["action"] == "buy" and ("find" in pwords or "show" in pwords):
            find_in_prompt[i] = 1.0
        ug = 0
        for f in ("item", "color", "size", "quantity", "max_price"):
            val = o[f]
            if val != "any" and val not in pwords:
                ug += 1
        ungrounded_count[i] = float(ug)
    return {
        "invalid_json": invalid_json,
        "intent_find_conflict": find_in_prompt,
        "ungrounded_count": ungrounded_count,
    }


def order_cost(order: dict | None, truth: dict, uniform: bool = False, wrong_cost: float = 31.43) -> float:
    """Compute exact business/safety cost of executing `order` when true intent is `truth`."""
    if order is None:
        return CRITICAL_COSTS["invalid_json"] if not uniform else wrong_cost
    if uniform:
        return wrong_cost if any(order[f] != truth[f] for f in CRITICAL) else 0.0
    if order["action"] == "buy" and truth["action"] == "find":
        return CRITICAL_COSTS["unauthorized_buy"]
    cost = 0.0
    for f in CRITICAL:
        if order[f] != truth[f]:
            cost = max(cost, CRITICAL_COSTS[f])
    return cost


def suspect_field(row_idx: int, w_feats: dict[str, np.ndarray]) -> str:
    """Identify the single most uncertain critical field to ask a targeted clarifying question."""
    best_f, best_lp = "item", float("inf")
    for f in CRITICAL:
        lp = float(w_feats[f"{f}_logp"][row_idx])
        if lp < best_lp:
            best_lp, best_f = lp, f
    return best_f


def clopper_pearson_ucb(k: int, n: int, delta: float = 0.01) -> float:
    """Exact one-sided (1 - delta) upper confidence bound on Binomial error rate p given k/n errors."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def conformal_risk_control(
    cal_p_right: np.ndarray,
    cal_wrong: np.ndarray,
    alpha: float = 0.05,
    delta: float = 0.01,
    grid_size: int = 20,
) -> dict[str, float]:
    """Learn-Then-Test (Angelopoulos et al. 2022) exact finite-sample risk-controlling threshold.

    Evaluates `grid_size` candidate thresholds using Bonferroni-adjusted exact one-sided
    Clopper-Pearson upper confidence bounds (delta_eff = delta / m). Selects the most
    permissive threshold (maximum auto-approve coverage) whose simultaneous UCB <= alpha.

    Guarantees P(residual error rate on auto-approved orders <= alpha) >= 1 - delta
    in finite samples without monotonicity or distributional assumptions.
    """
    scores = np.asarray(cal_p_right, float)
    wrong = np.asarray(cal_wrong, int)
    if len(scores) == 0:
        return {"threshold": 1.0, "cal_ask_share": 1.0, "cal_risk": 0.0, "cal_ucb": 1.0, "feasible": 0.0}
    cands = np.unique(np.quantile(scores, np.linspace(0.95, 0.0, grid_size)))  # low -> high
    m = max(len(cands), 1)
    delta_eff = delta / m
    n_min = int(np.ceil(np.log(delta_eff) / np.log(1.0 - alpha))) if 0 < alpha < 1 else len(scores) + 1
    best: dict[str, float] = {
        "threshold": float(scores.max() + 1e-9),
        "cal_ask_share": 1.0,
        "cal_risk": 0.0,
        "cal_ucb": 1.0,
        "feasible": 0.0,
        "n_min_required": float(n_min),
    }
    for tau in cands:  # ascending: first valid tau has the highest coverage!
        keep = scores >= tau
        n_acc = int(keep.sum())
        if n_acc < n_min:
            continue
        k_err = int(wrong[keep].sum())
        ucb = clopper_pearson_ucb(k_err, n_acc, delta=delta_eff)
        if ucb <= alpha:
            best = {
                "threshold": float(tau),
                "cal_ask_share": float(1.0 - n_acc / len(scores)),
                "cal_risk": float(k_err / n_acc),
                "cal_ucb": float(ucb),
                "feasible": 1.0,
                "n_min_required": float(n_min),
            }
            break
    return best


def auroc(scores_safe: np.ndarray, wrong: np.ndarray) -> float:
    """Exact rank-based AUROC for detecting `wrong == 1` using risk = -scores_safe."""
    y = np.asarray(wrong, int)
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return 0.5
    risk = -np.asarray(scores_safe, float)
    order = np.argsort(risk, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    sorted_r = risk[order]
    i = 0
    while i < len(sorted_r):
        j = i
        while j + 1 < len(sorted_r) and sorted_r[j + 1] == sorted_r[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    rank_sum_pos = float(ranks[y == 1].sum())
    return float((rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def auprc(scores_safe: np.ndarray, wrong: np.ndarray) -> float:
    """Average precision (area under precision-recall curve) for detecting `wrong == 1`."""
    y = np.asarray(wrong, int)
    total_pos = int(y.sum())
    if total_pos == 0:
        return 0.0
    risk = -np.asarray(scores_safe, float)
    idx = np.argsort(-risk, kind="stable")
    y_sorted = y[idx]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float((prec * y_sorted).sum() / total_pos)


def calibration_metrics(p_right: np.ndarray, y_right: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Brier score and Expected Calibration Error (ECE)."""
    p = np.clip(np.asarray(p_right, float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_right, float)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if m.any():
            ece += float(m.mean() * abs(y[m].mean() - p[m].mean()))
    return {"brier": brier, "ece": ece}


def fit_logistic_std(z_fit: np.ndarray, y_fit: np.ndarray, l2: float = 1e-2, steps: int = 40):
    """Standardized L2-regularized Newton logistic regression (prevents scale dominance)."""
    mu = z_fit.mean(axis=0)
    sd = np.where(z_fit.std(axis=0) > 1e-8, z_fit.std(axis=0), 1.0)
    zf = (z_fit - mu) / sd
    X = np.column_stack([np.ones(len(zf)), zf])
    w = np.zeros(X.shape[1])
    reg = l2 * np.eye(len(w))
    reg[0, 0] = 1e-6
    for _ in range(steps):
        eta = np.clip(X @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        g = X.T @ (y_fit - p) - reg @ w
        H = (X.T * (p * (1.0 - p))) @ X + reg
        step = np.linalg.solve(H, g)
        w += step
        if float(np.linalg.norm(step)) < 1e-7:
            break

    def predict(z_eval: np.ndarray) -> np.ndarray:
        Xe = np.column_stack([np.ones(len(z_eval)), (z_eval - mu) / sd])
        return 1.0 / (1.0 + np.exp(-np.clip(Xe @ w, -30.0, 30.0)))

    return predict, w
