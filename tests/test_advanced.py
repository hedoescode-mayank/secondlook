"""Unit tests for schema-aware theory, adaptive speculation, BiPromptLM, and conformal risk control."""
import numpy as np
import pytest
import torch

from secondlook.check import token_logp
from secondlook.decode import plain, plain_with_signals, speculative_adaptive
from secondlook.model import GPT
from secondlook.orders import END, ID, PAD, SEP, batch, field_of, order_words, sample
from secondlook.safety import (
    BiPromptLM,
    auprc,
    auroc,
    calibration_metrics,
    clopper_pearson_ucb,
    conformal_risk_control,
    fit_logistic_std,
    lexical_grounding_features,
    order_cost,
)
from secondlook.theory import (
    acceptance_rate,
    acceptance_rate_nonhomogeneous,
    expected_tokens_nonhomogeneous,
    fit_roofline_cost,
    optimal_draft_depth,
    predict_schema_step,
    should_draft_next,
    tokens_per_step,
)


def test_nonhomogeneous_reduces_to_homogeneous():
    for a in (0.2, 0.56, 0.9):
        for g in (1, 3, 5):
            probs = [a] * g
            assert expected_tokens_nonhomogeneous(probs) == pytest.approx(float(tokens_per_step(a, g)), rel=1e-12)
            assert acceptance_rate_nonhomogeneous(probs) == pytest.approx(float(acceptance_rate(a, g)), rel=1e-12)


def test_optimal_draft_depth_and_dinkelbach_rule():
    # High-confidence structure tokens then a hard token: should draft all 4 easy tokens, stop before 0.05
    probs = [0.99, 0.99, 0.99, 0.99, 0.05, 0.99]
    assert optimal_draft_depth(probs, r=0.12) == 4
    # Hard token right at start with high draft cost -> 0
    assert optimal_draft_depth([0.05, 0.99], r=0.20) == 0
    # Online stopping rule agrees with marginal improvement check
    assert should_draft_next(0.99, 1.0, 1.0, 0, 0.12) is True
    assert should_draft_next(0.05, 0.96, 4.88, 4, 0.12) is False


def test_predict_schema_step_conservation_and_homogeneous_match():
    rng = np.random.default_rng(7)
    seqs = [field_of([ID[w] for w in order_words(sample(rng)[1])]) for _ in range(10)]
    # With uniform probability a=1.0, acceptance rate must be exactly 1.0
    res_perfect = predict_schema_step({"structure": 1.0, "action": 1.0, "item": 1.0, "color": 1.0, "size": 1.0, "quantity": 1.0, "max_price": 1.0, "note": 1.0}, seqs, g=3)
    assert res_perfect["acceptance_rate_predicted"] == pytest.approx(1.0, abs=1e-12)
    # With zero probability a=0.0, tokens per step must be exactly 1.0
    res_zero = predict_schema_step({"structure": 0.0, "action": 0.0, "item": 0.0, "color": 0.0, "size": 0.0, "quantity": 0.0, "max_price": 0.0, "note": 0.0}, seqs, g=3)
    assert res_zero["tokens_per_step_predicted"] == pytest.approx(1.0, abs=1e-12)
    assert res_zero["acceptance_rate_predicted"] == pytest.approx(0.0, abs=1e-12)


@pytest.fixture(scope="module")
def toy_nets():
    torch.manual_seed(42)
    return GPT(32, 2).eval(), GPT(16, 1).eval()


@pytest.mark.parametrize("mode", ["fixed", "confidence", "schema", "hybrid"])
def test_adaptive_speculation_is_bit_exact(toy_nets, mode):
    big, small = toy_nets
    f_acc = {"structure": 0.99, "action": 0.9, "item": 0.7, "color": 0.9, "size": 0.9, "quantity": 0.15, "max_price": 0.05, "note": 0.99}
    for s in range(5):
        prompt = np.random.default_rng(100 + s).integers(4, 50, 18 + s).tolist()
        base = plain(big, prompt)
        adv = speculative_adaptive(
            big, small, prompt, max_guesses=6, min_guesses=0, r=0.12, mode=mode, field_acc=f_acc, capture_signals=True
        )
        assert adv.ids == base.ids
        assert len(adv.token_logp) == len(adv.ids)
        assert len(adv.token_margin) == len(adv.ids)
        assert len(adv.token_entropy) == len(adv.ids)
        if mode == "fixed":
            assert adv.steps <= base.steps


def test_zero_overhead_signals_match_token_logp(toy_nets):
    big, small = toy_nets
    x, start, _ = batch(3, np.random.default_rng(9))
    prompt = x[0, : start[0]].tolist()
    p_sig = plain_with_signals(big, prompt)
    a_sig = speculative_adaptive(big, small, prompt, max_guesses=4, mode="confidence", capture_signals=True)
    assert p_sig.ids == a_sig.ids
    # Compare against exact single-pass token_logp
    seq = np.full((1, len(prompt) + len(p_sig.ids)), PAD)
    seq[0, : len(prompt)] = prompt
    seq[0, len(prompt) :] = p_sig.ids
    ref = token_logp(big, seq, np.array([len(prompt)]))[0, len(prompt) :]
    np.testing.assert_allclose(p_sig.token_logp, ref, atol=1e-4)
    np.testing.assert_allclose(a_sig.token_logp, ref, atol=1e-4)


def test_biprompt_lm_scores_only_prompt_without_leakage():
    torch.manual_seed(0)
    lm = BiPromptLM(width=16, layers=1)
    x, start, _ = batch(4, np.random.default_rng(3))
    loss = lm.loss(x, start)
    assert torch.isfinite(loss) and loss.detach().item() > 0
    fwd, bwd, joint = lm.token_scores(x, start)
    assert fwd.shape == x.shape and bwd.shape == x.shape
    # Output tokens must remain zero
    for i in range(4):
        assert np.all(fwd[i, start[i] :] == 0.0)
        assert np.all(bwd[i, start[i] :] == 0.0)
    feats = lm.prompt_features(x, start)
    assert len(feats["prompt_joint_min"]) == 4


def test_conformal_risk_control_and_metrics():
    rng = np.random.default_rng(0)
    n = 2500
    scores = rng.random(n)
    wrong = (rng.random(n) < np.where(scores > 0.7, 0.01, 0.40)).astype(int)
    crc = conformal_risk_control(scores, wrong, alpha=0.05, delta=0.01)
    assert crc["feasible"] == 1.0
    assert crc["cal_ucb"] <= 0.05
    assert crc["threshold"] == pytest.approx(0.70, abs=0.06)
    assert clopper_pearson_ucb(0, 100, delta=0.01) < 0.05
    assert auroc(scores, wrong) > 0.68
    assert auprc(scores, wrong) > 0.35
    cal = calibration_metrics(scores, 1 - wrong)
    assert 0.0 <= cal["brier"] <= 1.0 and 0.0 <= cal["ece"] <= 1.0


def test_lexical_grounding_and_asymmetric_costs():
    rng = np.random.default_rng(5)
    x, start, truth = batch(2, rng)
    orders = [dict(truth[0]), dict(truth[1])]
    orders[0]["action"] = "buy"
    truth_0_find = {**truth[0], "action": "find"}
    assert order_cost(orders[0], truth_0_find, uniform=False) == 100.0
    assert order_cost(orders[0], truth_0_find, uniform=True, wrong_cost=31.43) == 31.43
    assert order_cost(None, truth[0], uniform=False) == 100.0
    # Roofline fit
    rf = fit_roofline_cost([1, 4, 8, 16, 32], [0.1279, 0.1318, 0.1997, 0.2320, 0.2172])
    assert rf["log_r2"] > 0.7
