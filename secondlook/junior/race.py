"""Terminal animation comparing plain decoding with speculative decoding plus verification."""
from __future__ import annotations

import math


def frames(plain_ms: float, fast_ms: float, check_ms: float, words: list[str], step_ms: float = 100.0) -> list[str]:
    """Return per-timestep terminal frames comparing plain and speculative decoding runs.

    All timings are provided by the caller in milliseconds.
    """
    end_ms = max(plain_ms, fast_ms + check_ms)
    n_steps = int(math.ceil(end_ms / step_ms)) + 1
    n_words = len(words)
    out: list[str] = []
    for k in range(n_steps):
        t = min(k * step_ms, end_ms) if k == n_steps - 1 and end_ms % step_ms else k * step_ms
        p_count = n_words if plain_ms <= 0 else min(n_words, int(math.floor(n_words * t / plain_ms)))
        f_count = n_words if fast_ms <= 0 else min(n_words, int(math.floor(n_words * t / fast_ms)))

        plain_text = " ".join(words[:p_count])
        if t >= plain_ms:
            plain_line = f"PLAIN {plain_text} [BOUGHT]" if plain_text else "PLAIN [BOUGHT]"
        else:
            plain_line = f"PLAIN {plain_text}"

        fast_text = " ".join(words[:f_count])
        if t >= fast_ms + check_ms:
            fast_line = f"FAST  {fast_text} [ASKS FIRST]" if fast_text else "FAST  [ASKS FIRST]"
        elif t >= fast_ms:
            fast_line = f"FAST  {fast_text} [CHECKING]" if fast_text else "FAST  [CHECKING]"
        else:
            fast_line = f"FAST  {fast_text}"

        out.append(f"{plain_line}\n{fast_line}")
    return out
