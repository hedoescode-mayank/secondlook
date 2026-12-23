"""Acceptance tests for charting and terminal animation helpers."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def attempt(fn, *a, **k):
    try:
        return fn(*a, **k)
    except NotImplementedError as e:
        pytest.skip(f"{e} not started")


@pytest.mark.parametrize("name", ["guesses_chart", "field_chart"])
def test_j1_charts(tmp_path, name):
    from secondlook.junior import charts
    out = attempt(getattr(charts, name), json.loads((ROOT / "results/results.json").read_text()), tmp_path / "x.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 10_000


def test_j2_race():
    from secondlook.junior.race import frames
    f = attempt(frames, 1000, 600, 100, list("abcdefghij"))
    assert all(x.splitlines()[0].startswith("PLAIN ") and x.splitlines()[1].startswith("FAST  ") for x in f)
    assert len(f) == 11 and "[BOUGHT]" in f[-1] and "[ASKS FIRST]" in f[-1]
    assert "[CHECKING]" in f[6] and "[ASKS FIRST]" in f[7] and "[BOUGHT]" not in f[9]
    assert "a b c" in f[3].splitlines()[0] and "d" not in f[3].splitlines()[0]
