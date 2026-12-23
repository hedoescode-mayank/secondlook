"""All Second Look experiments on the trained small models. About 80 seconds.

    python experiments/train.py     once, about 6 minutes
    python experiments/run.py
"""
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
from secondlook.check import ask_user, caught_at, token_logp  # noqa: E402
from secondlook.decode import plain, speculative  # noqa: E402
from secondlook.model import GPT  # noqa: E402
from secondlook.orders import END, FIELDS, PAD, SEP, VOCAB, batch, field_of, parse  # noqa: E402
from secondlook.theory import (acceptance_rate, best_guesses, chance_from_rate, cost_per_guess, speedup,  # noqa: E402
                               tokens_per_step)
from train import SHAPES  # noqa: E402

torch.set_num_threads(1)
CRITICAL = tuple(f for f in FIELDS if f != "note")
WRONG_COST, ASK_COST = 31.43, 1.0               # the eggs, and an assumed cost of one question


def load(name):
    net = GPT(*SHAPES[name][:2])
    net.load_state_dict(torch.load(ROOT / "results" / f"{name}.pt", weights_only=True))
    return net.eval()


def paper_check():
    a = chance_from_rate(paper.ACCEPTANCE[3], 3)
    out = {"chance_per_guess": round(a, 4), "rate_5_predicted": round(float(acceptance_rate(a, 5)), 4), "rate_5_reported": round(paper.ACCEPTANCE[5], 4), "by_load": {}}
    for i, load_ in enumerate(paper.LOADS):
        s3, s5 = (paper.THROUGHPUT[g][i] / paper.THROUGHPUT[0][i] for g in (3, 5))
        r = cost_per_guess(a, 3, s3)
        best = best_guesses(a, r)
        out["by_load"][load_] = {
            "cost_per_guess": round(r, 4), "speedup_5_predicted": round(float(speedup(a, r, 5)), 3), "speedup_5_reported": round(s5, 3),
            "best_guesses": best, "gain_over_3_guesses": round(float(speedup(a, r, best) / s3 - 1), 4),
            "spare_ms_with_3_guesses": paper.TARGET_MS - paper.LATENCY_MS[3][i], "spare_ms_without": paper.TARGET_MS - paper.LATENCY_MS[0][i]}
    return out


@torch.inference_mode()
def first_gap(net, prompt, a, b):
    """Where two outputs first differ, the large model's score gap between its two best words."""
    j = next((k for k, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)))
    top = net(torch.tensor([prompt + a[:j]]))[0][0, -1].topk(2).values
    return float(top[0] - top[1])


@torch.inference_mode()
def write_all(net, x, start):
    """Greedy orders for many requests at once: group by prompt length, then decode together."""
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


def speed(writer, drafter, checker, x, start, n):
    prompts = [x[i, : start[i]].tolist() for i in range(n)]
    base, timing, res = [plain(writer, p) for p in prompts], defaultdict(list), {}
    for rep in range(3):                        # interleaved, best of 3, so background noise hits all alike
        for g in (0, 1, 2, 3, 5):
            t = time.perf_counter()
            runs = [plain(writer, p) if g == 0 else speculative(writer, drafter, p, g) for p in prompts]
            timing[g].append(time.perf_counter() - t)
            if rep == 0 and g:
                gaps = [first_gap(writer, p, a.ids, b.ids) for p, a, b in zip(prompts, base, runs) if a.ids != b.ids]
                made, ok = sum(r.guessed for r in runs), sum(r.accepted for r in runs)
                per_step = sum(len(r.ids) - 1 for r in runs) / sum(r.steps for r in runs)
                res[g] = {"different_text": len(gaps), "largest_gap_when_different": max(gaps, default=0.0), "acceptance_rate": round(ok / made, 4), "tokens_per_step": round(per_step, 3)}
        t = time.perf_counter()
        for p, r in zip(prompts, base):
            token_logp(checker, np.array([p + r.ids]), np.array([len(p)]))
        timing["check"].append(time.perf_counter() - t)
    ms = {k: min(v) / n * 1000 for k, v in timing.items()}
    a = chance_from_rate(res[3]["acceptance_rate"], 3)
    for g in res:
        res[g]["tokens_per_step_predicted"] = round(float(tokens_per_step(a, g)), 3)
        res[g]["ms_per_order"] = round(ms[g], 2)
    return {"plain_ms_per_order": round(ms[0], 2), "check_ms_per_order": round(ms["check"], 2), "check_share_of_writing": round(ms["check"] / ms[0], 4),
            "check_share_of_fastest": round(ms["check"] / min(ms[g] for g in (0, 1, 2, 3, 5)), 4), "chance_from_3_guesses": round(a, 4), "guesses": res}


@torch.inference_mode()
def by_field(writer, drafter, wrote, start):
    ids = torch.as_tensor(wrote)
    p, q = (torch.softmax(m(ids[:, :-1])[0], -1) for m in (writer, drafter))
    same, overlap = (p.argmax(-1) == q.argmax(-1)).numpy(), torch.minimum(p, q).sum(-1).numpy()
    hit = defaultdict(list)
    for i in range(len(wrote)):
        out = [t for t in wrote[i, start[i]:] if t != PAD]
        for j, f in enumerate(field_of(out)):
            hit[f].append((same[i, start[i] - 1 + j], overlap[i, start[i] - 1 + j]))
    return {f: {"greedy": round(float(np.mean([h[0] for h in v])), 4), "sampling": round(float(np.mean([h[1] for h in v])), 4), "tokens": len(v)}
            for f, v in hit.items()}


def fit_logistic(z, y, steps=30):
    """Newton's method for P(right) from scores. Two or three weights, so no library needed."""
    z = np.column_stack([np.ones(len(z)), z])
    w = np.zeros(z.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-z @ w))
        w += np.linalg.solve((z.T * (p * (1 - p))) @ z + 1e-3 * np.eye(len(w)), z.T @ (y - p) - 1e-3 * w)
    return lambda s: 1 / (1 + np.exp(-np.column_stack([np.ones(len(s)), s]) @ w))


def second_look(writer, checker, x, wrote, start, truth):
    orders = [parse(w[s:]) for w, s in zip(wrote, start)]
    buys = np.array([o is not None and o["action"] == "buy" for o in orders])
    wrong = np.array([o is None or any(o[f] != t[f] for f in CRITICAL) for o, t in zip(orders, truth)])
    own, other = token_logp(writer, wrote, start).sum(1), token_logp(checker, wrote, start).sum(1)
    half = np.arange(len(wrote)) < len(wrote) // 2
    fit, test = half & buys, ~half & buys
    squash = lambda s: -np.log1p(-s)            # log-probabilities have a long left tail
    views = {"writer_confidence": squash(own)[:, None], "checker_only": squash(other)[:, None], "both": np.column_stack([squash(own), squash(other)])}
    n, bad = int(test.sum()), wrong[test]
    out = {"orders": len(wrote), "invalid_json": int(sum(o is None for o in orders)), "purchases_tested": n, "wrong_purchases": int(bad.sum()), "wrong_purchase_rate": round(float(bad.mean()), 4),
           "bought_when_asked_to_find": round(float(np.mean([t["action"] == "find" for t, k in zip(truth, test) if k])), 4), "views": {}}
    rng = np.random.default_rng(0)
    scores = {k: fit_logistic(v[fit], (~wrong[fit]).astype(float))(v[test]) for k, v in views.items()}
    pick = rng.integers(0, n, (500, n))
    base = np.array([caught_at(scores["writer_confidence"][i], bad[i], .1) for i in pick])
    for k, p in scores.items():
        ask = ask_user(p, WRONG_COST, ASK_COST)
        gain = np.array([caught_at(p[i], bad[i], .1) for i in pick]) - base
        out["views"][k] = {
            "caught_if_10pct_asked": round(caught_at(p, bad, .1), 4), "gain_95": np.quantile(gain, [.025, .975]).round(4).tolist(),
            "caught_if_20pct_asked": round(caught_at(p, bad, .2), 4),
            "rule_ask_share": round(float(ask.mean()), 4), "rule_wrong_purchases_left": round(float((bad & ~ask).mean()), 4),
            "rule_cost_per_order": round(float((ASK_COST * ask + WRONG_COST * (bad & ~ask)).mean()), 3)}
    # Not planned in advance: why does the check add so little, and when is asking selective?
    said = [{VOCAB[t] for t in w[:s]} for w, s in zip(x, start)]
    lost = np.array([any(o[f] != t[f] and t[f] != "any" and t[f] not in heard for f in CRITICAL if f != "action")
                     for o, t, heard in zip(orders, truth, said)])
    out["wrong_purchases_where_the_true_word_was_never_heard"] = round(float(lost[test][bad].mean()), 4)
    p = scores["writer_confidence"]
    out["lowest_error_chance"] = round(float((1 - p).min()), 4)
    out["by_question_cost"] = {c: {"ask_share": round(float((a := ask_user(p, WRONG_COST, c)).mean()), 4),
                                   "wrong_purchases_left": round(float((bad & ~a).mean()), 4),
                                   "cost_per_order": round(float((c * a + WRONG_COST * (bad & ~a)).mean()), 3)} for c in (1, 3, 5, 10)}
    out["cost_per_order_without_check"] = round(float(WRONG_COST * bad.mean()), 3)
    return out


def main():
    print("Expected time: about 80 seconds on 4 CPU cores.", flush=True)
    start_time = time.time()
    writer, drafter, checker = (load(n) for n in SHAPES)
    x, start, truth = batch(8000, np.random.default_rng(12345))
    assert (x[np.arange(len(x)), start - 1] == SEP).all()
    res = {"paper": paper_check(), "speed": speed(writer, drafter, checker, x, start, 100)}
    wrote = write_all(writer, x, start)
    res["acceptance_by_field"] = by_field(writer, drafter, wrote[:1000], start[:1000])
    res["second_look"] = second_look(writer, checker, x, wrote, start, truth)
    res["seconds"] = round(time.time() - start_time, 1)
    (ROOT / "results/results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
