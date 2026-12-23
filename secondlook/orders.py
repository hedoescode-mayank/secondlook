"""A small made-up shopping language: noisy request in, JSON order out.

It is hard on purpose: people change their mind mid-sentence, name things they do not want,
and some words are misheard, so even a good model makes real mistakes.
"""
from __future__ import annotations

import json

import numpy as np

ACTIONS = ["find", "buy"]
ITEMS = "eggs milk bread rice shoes socks laptop phone chair lamp soap towel coffee tea book bag".split()
COLORS = "any brown white black red blue green".split()
SIZES = "any small medium large".split()
NUMBERS = "one two three four five six seven eight nine ten".split()
PRICES = [str(p) for p in range(10, 201, 10)]
NOTES = [n.split() for n in ("leave it at the back door", "call me when you arrive", "please wrap it as a gift",
                             "deliver it after six today", "give it to the front desk", "no bag please thank you")]
FIELDS = ("action", "item", "color", "size", "quantity", "max_price", "note")
GLUE = ("please can you i want need the a in under dollars not no wait make it actually just show me do yet "
        "order get look for buy find price options for and").split()
PUNCT = ["<pad>", "<go>", "<sep>", "<end>", "{", "}", ":", ",", '"']
VOCAB = list(dict.fromkeys(PUNCT + [f'"{f}"' for f in FIELDS] + ACTIONS + ITEMS + COLORS + SIZES + NUMBERS + PRICES
                           + [w for n in NOTES for w in n] + GLUE))
ID = {w: i for i, w in enumerate(VOCAB)}
PAD, GO, SEP, END = (ID[x] for x in PUNCT[:4])
WORDS = [w for w in VOCAB if w not in PUNCT and not w.startswith('"')]


def order_words(order: dict) -> list[str]:
    out = ["{"]
    for i, f in enumerate(FIELDS):
        out += ([","] if i else []) + [f'"{f}"', ":"] + (['"', *order[f], '"'] if f == "note" else [order[f]])
    return out + ["}", "<end>"]


def parse(ids) -> dict | None:
    """Back to a dict, or None if the text is not a valid order."""
    words = [VOCAB[i] for i in ids]
    if "<end>" in words:
        words = words[: words.index("<end>") + 1]
    order, i = {}, 1
    try:
        for k, f in enumerate(FIELDS):
            i += k > 0
            if words[i] != f'"{f}"' or words[i + 1] != ":":
                return None
            i += 2
            if f == "note":
                stop = words.index('"', i + 1)
                order[f], i = words[i + 1: stop], stop + 1
            else:
                order[f], i = words[i], i + 1
    except (ValueError, IndexError):
        return None
    return order if order_words(order) == words else None


def to_json(order: dict) -> str:
    return json.dumps({**order, "note": " ".join(order["note"])})


def sample(rng, noise: float = 0.05) -> tuple[list[str], dict]:
    pick = lambda xs: xs[rng.integers(len(xs))]
    order = {"action": pick(ACTIONS), "item": pick(ITEMS), "color": pick(COLORS), "size": pick(SIZES),
             "quantity": pick(NUMBERS), "max_price": pick(PRICES), "note": pick(NOTES)}
    if order["action"] == "buy":
        text = pick(["please buy", "can you order", "i want to get", "buy me"]).split()
    else:
        text = pick(["please find", "can you look for", "just show me", "do not buy yet just find", "i want to buy but first find"]).split()
    if rng.random() < .3:
        text += [pick(NUMBERS), "no", "wait"]           # changes their mind
    text.append(order["quantity"])
    if order["size"] != "any":
        text += (["not", pick(SIZES[1:]), "but"] if rng.random() < .3 else []) + [order["size"]]
    if order["color"] != "any":
        text.append(order["color"])
    text += [order["item"], "under"]
    if rng.random() < .2:
        text += [pick(PRICES), "actually"]
    text += [order["max_price"], "dollars", *order["note"]]
    text = [w if w in ID else "the" for w in text]
    return [pick(WORDS) if rng.random() < noise else w for w in text], order


def batch(n: int, rng, length: int = 72):
    """Token ids (n, length), the index of the first output token, and the true orders."""
    x, start, truth = np.full((n, length), PAD), np.zeros(n, int), []
    for i in range(n):
        text, order = sample(rng)
        ids = [GO, *(ID[w] for w in text), SEP, *(ID[w] for w in order_words(order))]
        x[i, : len(ids)], start[i] = ids, len(text) + 2
        truth.append(order)
    return x, start, truth


def field_of(ids) -> list[str]:
    """For each output token: 'structure', or the field its value belongs to."""
    names, current = {ID[f'"{f}"']: f for f in FIELDS}, "structure"
    fixed, out = {ID[w] for w in ("{", "}", ":", ",", '"', "<end>")} | set(names), []
    for t in ids:
        current = names.get(int(t), current)
        out.append("structure" if int(t) in fixed else current)
    return out
