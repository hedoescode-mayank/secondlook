"""A small GPT with a key-value cache that can be rolled back, which speculation needs."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .orders import PAD, VOCAB

LENGTH = 72


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, past=None):
        b, t, w = x.shape
        q, k, v = (z.view(b, t, self.heads, -1).transpose(1, 2) for z in self.qkv(self.n1(x)).chunk(3, -1))
        seen = 0
        if past is not None:
            seen = past[0].shape[2]
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        mask = torch.ones(t, seen + t, dtype=torch.bool).tril(seen)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, w))
        return x + self.mlp(self.n2(x)), (k, v)


class GPT(nn.Module):
    def __init__(self, width: int, layers: int, heads: int = 4):
        super().__init__()
        self.token, self.place = nn.Embedding(len(VOCAB), width), nn.Embedding(LENGTH + 8, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, len(VOCAB), bias=False)
        self.head.weight = self.token.weight
        for table in (self.token, self.place):         # same scale, or positions drown the words
            nn.init.normal_(table.weight, std=.02)

    def forward(self, ids, past=None):
        seen = past[0][0].shape[2] if past else 0
        x, new = self.token(ids) + self.place(torch.arange(seen, seen + ids.shape[1])), []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, past[i] if past else None)
            new.append(kv)
        return self.head(self.norm(x)), new


def rollback(past, length: int):
    """Forget every token after `length`, as if it had never been read."""
    return [(k[:, :, :length], v[:, :, :length]) for k, v in past]


def loss_on(net, x, start):
    """Next-token loss on the output part only."""
    x = torch.as_tensor(x)
    logits, _ = net(x[:, :-1])
    y = x[:, 1:].clone()
    y[torch.arange(1, x.shape[1])[None] < torch.as_tensor(start)[:, None]] = PAD
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=PAD)
