"""How many tokens to guess: the maths of speculative decoding.

A small draft model guesses g tokens and the large model checks them in one pass. If each
guess is accepted with chance a, independently, and a guess costs r large-model steps:

    tokens per step   E(g) = 1 + a + ... + a^g = (1 - a^(g+1)) / (1 - a)
    cost per step     C(g) = 1 + g r
    speed-up          S(g) = E(g) / C(g)

The first line is the geometric series, the same trick as n(n+1)/2 for a plain sum.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw


def tokens_per_step(a, g):
    a, g = np.asarray(a, float), np.asarray(g, float)
    return np.where(a >= 1, g + 1, (1 - a ** (g + 1)) / np.where(a >= 1, 1, 1 - a))


def acceptance_rate(a, g):
    """Accepted guesses / all guesses, the number that serving tools report."""
    return (tokens_per_step(a, g) - 1) / g


def chance_from_rate(rate: float, g: int) -> float:
    """Invert acceptance_rate for the per-guess chance a. It is monotone, so the root is unique."""
    if not 0 < rate < 1:
        raise ValueError("rate must be between 0 and 1")
    return brentq(lambda a: acceptance_rate(a, g) - rate, 1e-9, 1 - 1e-9)


def speedup(a, r, g):
    return tokens_per_step(a, g) / (1 + np.asarray(g, float) * r)


def best_guesses(a: float, r: float) -> int:
    """Best whole number of guesses, without a search. 0 means do not speculate.

    Setting dS/dg = 0 with u = -(g+1) ln a gives exp(u) = 1 + u + c, c = (1-r)(-ln a)/r,
    whose solution is u = -(1+c) - W(-exp(-(1+c))) on the lower Lambert W branch.
    S has a single peak, so the best integer is next to the real solution.
    """
    if not 0 < a < 1 or r <= 0:
        raise ValueError("need 0 < a < 1 and r > 0")
    if a <= r:                                  # S(1) <= 1, and later guesses are worth even less
        return 0
    rate = -np.log(a)
    c = (1 - r) * rate / r
    if c > 700:                                 # exp underflows; use W(-e^-y) = -y - ln(y) - ...
        y = 1 + c
        u = np.log(y) + np.log(y) / y
    else:
        u = float(-(1 + c) - lambertw(-np.exp(-(1 + c)), -1).real)
    g = max(u / rate - 1, 0)
    near = np.array([np.floor(g), np.ceil(g)])
    return int(near[speedup(a, r, near).argmax()])


def cost_per_guess(a: float, g: int, measured_speedup: float) -> float:
    """r implied by a measured speed-up."""
    return float((tokens_per_step(a, g) / measured_speedup - 1) / g)


def expected_tokens_nonhomogeneous(probs) -> float:
    """Exact expected tokens per step for position-dependent acceptance chances [a_0, ..., a_{g-1}].

    E = 1 + sum_{k=1}^{g} prod_{j=0}^{k-1} a_j.
    Reduces to tokens_per_step(a, g) when all a_j == a.
    """
    p = np.asarray(probs, float)
    if p.size == 0:
        return 1.0
    return float(1.0 + np.cumprod(p).sum())


def acceptance_rate_nonhomogeneous(probs) -> float:
    """Accepted guesses / drafted guesses for position-dependent chances [a_0, ..., a_{g-1}]."""
    p = np.asarray(probs, float)
    if p.size == 0:
        return 0.0
    return float(np.cumprod(p).sum() / p.size)


def optimal_draft_depth(cond_probs, r: float) -> int:
    """Exact g in {0, ..., len(cond_probs)} maximizing E(g) / (1 + g * r) for known next-token chances."""
    p = np.asarray(cond_probs, float)
    best_g, best_val = 0, 1.0
    cum = 1.0
    expected = 1.0
    for k, a in enumerate(p, start=1):
        cum *= float(a)
        expected += cum
        val = expected / (1.0 + k * r)
        if val > best_val:
            best_val, best_g = val, k
    return best_g


def should_draft_next(next_prob: float, cum_prob: float, cur_expected: float, drafted: int, r: float) -> bool:
    """Online Dinkelbach fractional-programming stopping rule.

    Drafting one more token strictly increases E / (1 + k*r) iff:
        cum_prob * next_prob > r * cur_expected / (1 + drafted * r).
    """
    if r <= 0:
        return next_prob > 0
    return (cum_prob * next_prob) > (r * cur_expected / (1.0 + drafted * r))


def predict_schema_step(field_acc: dict[str, float], field_sequences: list[list[str]], g: int) -> dict[str, float]:
    """Predict tokens/step and acceptance rate via Markov simulation of exact token-position probabilities.

    Unlike the homogeneous model (which assumes constant a across JSON keys and values), this tracks
    every step's starting position through the actual JSON schema acceptance vector.
    """
    total_tokens, total_steps, total_guessed, total_accepted = 0.0, 0.0, 0.0, 0.0
    for seq in field_sequences:
        probs = np.array([field_acc.get(f, 0.5) for f in seq], float)
        n = len(probs)
        # Dynamic programming over exact distribution of cursor position? Exact expectation via state probabilities!
        # State i = currently about to verify token i (already emitted token i-1), for i in 1..n-1.
        # Because exact transitions depend only on the prefix of probs[i : i+g], DP over position is EXACT!
        visits = np.zeros(n, float)
        if n <= 1:
            continue
        visits[1] = 1.0  # first token (index 0) is emitted during prefill
        for i in range(1, n):
            w = visits[i]
            if w <= 0:
                continue
            max_k = min(g, n - i)
            p_slice = probs[i : i + max_k]
            total_steps += w
            total_guessed += w * max_k
            # Probability of accepting EXACTLY k guesses (k = 0..max_k-1) then mismatching at i+k,
            # or accepting all max_k guesses and getting bonus token at i+max_k.
            surv = 1.0
            for k in range(max_k):
                total_accepted += w * surv * p_slice[k]
                reject_k = surv * (1.0 - p_slice[k])
                if reject_k > 0:
                    advance = k + 1  # k accepted guesses + 1 corrected target token
                    total_tokens += w * reject_k * advance
                    if i + advance < n:
                        visits[i + advance] += w * reject_k
                surv *= p_slice[k]
            # All max_k accepted -> bonus token (capped at END index n-1)
            if surv > 0:
                advance = min(max_k + 1, n - i)
                total_tokens += w * surv * advance
                if i + advance < n:
                    visits[i + advance] += w * surv
    return {
        "tokens_per_step_predicted": float(total_tokens / max(total_steps, 1e-12)),
        "acceptance_rate_predicted": float(total_accepted / max(total_guessed, 1e-12)),
    }


def fit_roofline_cost(loads, costs) -> dict[str, float]:
    """Fit draft cost coefficient r(c) = r_0 + r_1 * log2(c) and linear r(c) = a + b * c.

    Captures the memory-bandwidth-bound -> compute-bound transition as concurrency c rises.
    """
    c = np.asarray(loads, float)
    r = np.asarray(costs, float)
    x_log = np.log2(np.maximum(c, 1.0))
    b_log, a_log = np.polyfit(x_log, r, 1)
    pred_log = a_log + b_log * x_log
    ss_tot = float(np.sum((r - r.mean()) ** 2))
    r2_log = 1.0 - float(np.sum((r - pred_log) ** 2)) / max(ss_tot, 1e-12)
    b_lin, a_lin = np.polyfit(c, r, 1)
    pred_lin = a_lin + b_lin * c
    r2_lin = 1.0 - float(np.sum((r - pred_lin) ** 2)) / max(ss_tot, 1e-12)
    return {
        "log_intercept": float(a_log),
        "log_slope": float(b_log),
        "log_r2": float(r2_log),
        "lin_intercept": float(a_lin),
        "lin_slope": float(b_lin),
        "lin_r2": float(r2_lin),
        "predicted_by_load_log": [round(float(v), 4) for v in pred_log],
    }

