"""The second look. Writing is slow because tokens come one by one. Checking a finished
order needs a single pass, because every token is already known. That is what makes it cheap.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .orders import PAD


@torch.inference_mode()
def token_logp(net, x: np.ndarray, start: np.ndarray) -> np.ndarray:
    """log P(token | everything before it) for the output part, 0 elsewhere. One pass."""
    ids = torch.as_tensor(x)
    logits, _ = net(ids[:, :-1])
    logp = F.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0].numpy()
    out = np.zeros(x.shape)
    out[:, 1:] = logp
    out[(np.arange(x.shape[1])[None] < start[:, None]) | (x == PAD)] = 0
    return out


def ask_user(p_right: np.ndarray, wrong_cost: float, ask_cost: float) -> np.ndarray:
    """Ask when the expected cost of a wrong order is above the cost of a question."""
    return (1 - p_right) * wrong_cost > ask_cost


def caught_at(score: np.ndarray, wrong: np.ndarray, ask_share: float) -> float:
    """Share of wrong orders caught if the lowest-scoring `ask_share` of orders are questioned."""
    k = int(round(ask_share * len(score)))
    return float(wrong[np.argsort(score, kind="stable")[:k]].sum() / max(wrong.sum(), 1))
