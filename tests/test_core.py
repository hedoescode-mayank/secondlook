import numpy as np
import pytest
import torch

from secondlook.check import ask_user, caught_at, token_logp
from secondlook.decode import accept_or_fix, plain, speculative
from secondlook.model import GPT, rollback
from secondlook.orders import END, ID, batch, field_of, order_words, parse, sample
from secondlook.theory import (acceptance_rate, best_guesses, chance_from_rate, cost_per_guess, speedup, tokens_per_step)


def test_series_matches_the_sum_and_a_simulation():
    assert tokens_per_step(.6, 4) == pytest.approx(sum(.6 ** i for i in range(5)))
    assert tokens_per_step(1.0, 4) == 5
    hits = np.random.default_rng(0).random((200_000, 4)) < .6
    assert 1 + np.cumprod(hits, 1).sum(1).mean() == pytest.approx(float(tokens_per_step(.6, 4)), rel=.01)


def test_inverses():
    a = chance_from_rate(.355, 3)
    assert acceptance_rate(a, 3) == pytest.approx(.355)
    assert cost_per_guess(a, 3, float(speedup(a, .17, 3))) == pytest.approx(.17)


def test_closed_form_best_guess_matches_a_full_search():
    g = np.arange(0, 4000)
    for a in np.linspace(.02, .98, 49):
        for r in (.001, .01, .05, .1, .2, .5, .9, 1.5):
            values = speedup(a, r, g)
            assert values[best_guesses(a, r)] == pytest.approx(values.max(), rel=1e-12)


def test_sampling_rule_keeps_the_large_models_distribution():
    rng = np.random.default_rng(1)
    p, q = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
    n = 200_000
    draws = [accept_or_fix(p, q, t, u, v) for t, u, v in zip(rng.choice(5, n, p=q), rng.random(n), rng.random(n))]
    got = np.bincount([t for _, t in draws], minlength=5) / n
    np.testing.assert_allclose(got, p, atol=.006)
    assert np.mean([ok for ok, _ in draws]) == pytest.approx(np.minimum(p, q).sum(), abs=.006)


@pytest.fixture(scope="module")
def nets():
    torch.manual_seed(0)
    return GPT(32, 2).eval(), GPT(16, 1).eval()


def test_cache_and_rollback_match_a_fresh_pass(nets):
    ids = torch.randint(0, 50, (1, 12))
    full, _ = nets[0](ids)
    _, past = nets[0](ids[:, :9])
    part, _ = nets[0](ids[:, 5:], rollback(past, 5))
    torch.testing.assert_close(part, full[:, 5:], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("guesses", [1, 2, 3, 5, 8])
def test_speculation_never_changes_the_text(nets, guesses):
    big, small = nets
    for draft in (small, big):                             # a bad drafter and a perfect one
        for s in range(6):
            prompt = np.random.default_rng(s).integers(4, 60, 20 + s).tolist()
            a, b = plain(big, prompt), speculative(big, draft, prompt, guesses)
            assert a.ids == b.ids and b.steps <= a.steps
        if draft is big:
            assert b.accepted == b.guessed


def test_orders_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(300):
        _, order = sample(rng)
        ids = [ID[w] for w in order_words(order)]
        assert parse(ids) == order and parse(ids[:-3]) is None and len(field_of(ids)) == len(ids)
        assert parse([ids[0], ids[0], *ids[2:]]) is None
    x, start, truth = batch(5, rng)
    assert all(parse(x[i, start[i]:]) == truth[i] for i in range(5)) and (x == END).sum() == 5


def test_check_is_the_same_as_scoring_token_by_token(nets):
    x, start, _ = batch(3, np.random.default_rng(2))
    got = token_logp(nets[0], x, start)
    with torch.no_grad():
        t = start[1] + 4
        slow = torch.log_softmax(nets[0](torch.as_tensor(x[1:2, :t]))[0][0, -1], -1)[x[1, t]]
    assert got[1, t] == pytest.approx(float(slow), abs=1e-4) and np.all(got[1, : start[1]] == 0)


def test_asking():
    assert ask_user(np.array([.99, .5]), 31.43, 1.0).tolist() == [False, True]
    assert caught_at(np.array([.1, .9, .2, .8]), np.array([1, 0, 0, 1]), .25) == .5


def test_paper_tables_agree_with_each_other():
    """Little's law: throughput x latency = requests in flight, so a copying slip would show."""
    from secondlook import paper
    for g in paper.THROUGHPUT:
        for n, rate, ms in zip(paper.LOADS, paper.THROUGHPUT[g], paper.LATENCY_MS[g]):
            assert rate * ms / 1000 == pytest.approx(n, rel=.08)
