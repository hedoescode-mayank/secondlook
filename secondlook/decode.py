"""Plain and speculative greedy decoding, plus the exact sampling rule."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import LENGTH, rollback
from .orders import END


@dataclass
class Run:
    ids: list[int]
    steps: int = 0               # large-model passes after reading the prompt
    guessed: int = 0
    accepted: int = 0


@torch.inference_mode()
def plain(net, prompt: list[int]) -> Run:
    logits, past = net(torch.tensor([prompt]))
    run = Run([int(logits[0, -1].argmax())])
    while run.ids[-1] != END and len(prompt) + len(run.ids) < LENGTH:
        logits, past = net(torch.tensor([[run.ids[-1]]]), past)
        run.ids.append(int(logits[0, -1].argmax()))
        run.steps += 1
    return run


@torch.inference_mode()
def speculative(net, draft, prompt: list[int], guesses: int) -> Run:
    """Greedy speculative decoding. The output equals plain(net, prompt) token for token.

    Invariant at the top of the loop: both caches hold every token except the last one.
    """
    if guesses < 1:
        raise ValueError("guesses must be at least 1")
    logits, past = net(torch.tensor([prompt]))
    _, dpast = draft(torch.tensor([prompt]))
    run = Run([int(logits[0, -1].argmax())])
    while run.ids[-1] != END and len(prompt) + len(run.ids) < LENGTH:
        g = min(guesses, LENGTH - len(prompt) - len(run.ids))
        guess, last = [], run.ids[-1]
        for _ in range(g):
            out, dpast = draft(torch.tensor([[last]]), dpast)
            last = int(out[0, -1].argmax())
            guess.append(last)
        _, dpast = draft(torch.tensor([[last]]), dpast)           # so the cache is complete if all are accepted
        logits, past = net(torch.tensor([[run.ids[-1], *guess]]), past)
        want = logits[0].argmax(-1).tolist()                      # one pass checks every guess at once
        ok = next((i for i, (x, y) in enumerate(zip(guess, want)) if x != y), g)
        new = guess[:ok] + [want[ok]]
        if END in new:
            new = new[: new.index(END) + 1]
        run.steps, run.guessed, run.accepted = run.steps + 1, run.guessed + g, run.accepted + ok
        run.ids += new
        keep = len(prompt) + len(run.ids) - 1
        past, dpast = rollback(past, keep), rollback(dpast, keep)
    run.ids = run.ids[: LENGTH - len(prompt)]
    return run


def accept_or_fix(p: np.ndarray, q: np.ndarray, token: int, u: float, v: float) -> tuple[bool, int]:
    """Sampling version for one guess: p = large model, q = draft, `token` was drawn from q.

    Accept with chance min(1, p/q), else draw from the leftover max(p - q, 0). The result
    follows p exactly, and a guess is accepted with chance sum(min(p, q)).
    """
    if u * q[token] < p[token]:
        return True, token
    left = np.maximum(p - q, 0)
    cdf = np.cumsum(left)
    return False, int(min(np.searchsorted(cdf, v * cdf[-1], side="right"), len(p) - 1))


@dataclass
class AdaptiveRun(Run):
    """Run metadata extended with zero-overhead uncertainty signals and draft depth trace."""
    token_logp: list[float] | None = None
    token_margin: list[float] | None = None
    token_entropy: list[float] | None = None
    draft_depths: list[int] | None = None


def _logit_stats(logits_vec: torch.Tensor, token: int) -> tuple[float, float, float]:
    """Exact (log_prob, top1-top2 margin, entropy) from a single logits vector already computed."""
    logp_all = torch.log_softmax(logits_vec, dim=-1)
    p_all = logp_all.exp()
    top2 = torch.topk(logits_vec, 2).values
    logp = float(logp_all[token])
    margin = float(top2[0] - top2[1])
    entropy = float(-(p_all * logp_all).sum())
    return logp, margin, entropy


def _expected_field_for_next(ids_so_far: list[int], field_acc: dict[str, float], default_acc: float = 0.5) -> float:
    """Predict acceptance chance of the NEXT token using JSON schema structure (orders.py)."""
    from .orders import FIELDS, ID, VOCAB

    if not ids_so_far:
        return field_acc.get("structure", 1.0)
    last_w = VOCAB[ids_so_far[-1]]
    if last_w == "{":
        return field_acc.get("structure", 1.0)
    # Count how many keys already emitted and detect whether we're right after ':' of a known field
    if last_w == ":" and len(ids_so_far) >= 2:
        key_w = VOCAB[ids_so_far[-2]].strip('"')
        if key_w in FIELDS:
            return field_acc.get(key_w, default_acc)
    # Inside note quotes: note tokens have high acceptance
    quote_count = sum(1 for t in ids_so_far if VOCAB[t] == '"')
    if quote_count % 2 == 1:
        return field_acc.get("note", 0.99)
    return field_acc.get("structure", 1.0)


@torch.inference_mode()
def speculative_adaptive(
    net,
    draft,
    prompt: list[int],
    max_guesses: int = 8,
    min_guesses: int = 1,
    r: float = 0.12,
    mode: str = "hybrid",
    field_acc: dict[str, float] | None = None,
    conf_power: float = 1.0,
    capture_signals: bool = False,
) -> AdaptiveRun:
    """Exact lossless speculative decoding with online Dinkelbach adaptive draft depth + lazy draft KV.

    Modes:
      - "fixed":      always draft `max_guesses` tokens (matches `speculative` with lazy draft KV)
      - "confidence": stop drafting when drafter top-1 probability says marginal gain < threshold
      - "schema":     stop drafting using JSON schema field acceptance priors `field_acc`
      - "hybrid":     combine schema prior and drafter confidence: a_hat = min(schema_a, q_max^conf_power)
    """
    from .theory import should_draft_next

    if mode not in ("fixed", "confidence", "schema", "hybrid"):
        raise ValueError(f"unknown mode: {mode}")
    if mode in ("schema", "hybrid") and field_acc is None:
        raise ValueError("field_acc is required for schema/hybrid mode")

    logits, past = net(torch.tensor([prompt]))
    _, dpast = draft(torch.tensor([prompt]))
    first_tok = int(logits[0, -1].argmax())
    run = AdaptiveRun(
        [first_tok],
        token_logp=[] if capture_signals else None,
        token_margin=[] if capture_signals else None,
        token_entropy=[] if capture_signals else None,
        draft_depths=[],
    )
    if capture_signals:
        lp, mg, ent = _logit_stats(logits[0, -1], first_tok)
        run.token_logp.append(lp)
        run.token_margin.append(mg)
        run.token_entropy.append(ent)

    while run.ids[-1] != END and len(prompt) + len(run.ids) < LENGTH:
        cap = min(max_guesses, LENGTH - len(prompt) - len(run.ids))
        guess: list[int] = []
        # Sync draft KV cache lazily: draft cache holds len(prompt) + len(run.ids) - 1 tokens,
        # OR fewer if previous step accepted all drafts (handled by dpast rollback below).
        d_seen = dpast[0][0].shape[2]
        full_prefix = prompt + run.ids[:-1]
        feed = full_prefix[d_seen:] + [run.ids[-1]]

        cum_prob, cur_exp = 1.0, 1.0
        cur_ids = list(run.ids)
        for k in range(cap):
            out, dpast = draft(torch.tensor([feed]), dpast)
            probs = torch.softmax(out[0, -1], dim=-1)
            q_max, next_tok_t = probs.max(dim=-1)
            next_tok = int(next_tok_t)

            if mode == "fixed":
                keep_draft = True
                a_hat = 1.0
            elif mode == "confidence":
                a_hat = float(q_max) ** conf_power
                keep_draft = (k < min_guesses) or should_draft_next(a_hat, cum_prob, cur_exp, k, r)
            elif mode == "schema":
                a_hat = _expected_field_for_next(cur_ids, field_acc)  # type: ignore[arg-type]
                keep_draft = (k < min_guesses) or should_draft_next(a_hat, cum_prob, cur_exp, k, r)
            else:  # hybrid
                a_schema = _expected_field_for_next(cur_ids, field_acc)  # type: ignore[arg-type]
                a_conf = float(q_max) ** conf_power
                a_hat = min(a_schema, a_conf)
                keep_draft = (k < min_guesses) or should_draft_next(a_hat, cum_prob, cur_exp, k, r)

            if not keep_draft:
                break
            guess.append(next_tok)
            cur_ids.append(next_tok)
            cum_prob *= a_hat
            cur_exp += cum_prob
            feed = [next_tok]
            if next_tok == END:
                break

        g = len(guess)
        run.draft_depths.append(g)  # type: ignore[union-attr]
        # Verify all g drafted tokens + emit bonus token in ONE target-model forward pass
        logits, past = net(torch.tensor([[run.ids[-1], *guess]]), past)
        want = logits[0].argmax(-1).tolist()
        ok = next((i for i, (x, y) in enumerate(zip(guess, want)) if x != y), g)
        new = guess[:ok] + [want[ok]]
        if END in new:
            new = new[: new.index(END) + 1]
        if capture_signals:
            for idx, tok in enumerate(new):
                lp, mg, ent = _logit_stats(logits[0, idx], tok)
                run.token_logp.append(lp)  # type: ignore[union-attr]
                run.token_margin.append(mg)  # type: ignore[union-attr]
                run.token_entropy.append(ent)  # type: ignore[union-attr]

        run.steps += 1
        run.guessed += g
        run.accepted += ok
        run.ids += new
        keep = len(prompt) + len(run.ids) - 1
        past = rollback(past, keep)
        # Lazy draft KV rollback: only keep up to min(current_dpast_len, keep)
        d_len = dpast[0][0].shape[2]
        dpast = rollback(dpast, min(d_len, keep))

    run.ids = run.ids[: LENGTH - len(prompt)]
    if capture_signals:
        n = len(run.ids)
        run.token_logp = run.token_logp[:n]  # type: ignore[index]
        run.token_margin = run.token_margin[:n]  # type: ignore[index]
        run.token_entropy = run.token_entropy[:n]  # type: ignore[index]
    return run


@torch.inference_mode()
def plain_with_signals(net, prompt: list[int]) -> AdaptiveRun:
    """Plain greedy decoding capturing exact per-token (logp, margin, entropy) at ZERO extra forward passes."""
    logits, past = net(torch.tensor([prompt]))
    first_tok = int(logits[0, -1].argmax())
    lp, mg, ent = _logit_stats(logits[0, -1], first_tok)
    run = AdaptiveRun([first_tok], token_logp=[lp], token_margin=[mg], token_entropy=[ent], draft_depths=[])
    while run.ids[-1] != END and len(prompt) + len(run.ids) < LENGTH:
        logits, past = net(torch.tensor([[run.ids[-1]]]), past)
        tok = int(logits[0, -1].argmax())
        lp, mg, ent = _logit_stats(logits[0, -1], tok)
        run.ids.append(tok)
        run.token_logp.append(lp)  # type: ignore[union-attr]
        run.token_margin.append(mg)  # type: ignore[union-attr]
        run.token_entropy.append(ent)  # type: ignore[union-attr]
        run.steps += 1
    return run

