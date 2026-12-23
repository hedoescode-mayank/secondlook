"""Train writer, drafter and checker from scratch, in parallel. About 6 minutes on 4 cores."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secondlook.model import GPT, loss_on  # noqa: E402
from secondlook.orders import batch  # noqa: E402

SHAPES = {"writer": (128, 2, 1), "drafter": (32, 1, 2), "checker": (128, 2, 3)}   # width, layers, seed


def train(name, steps=1500, size=64):
    width, layers, seed = SHAPES[name]
    torch.manual_seed(seed)
    rng, net, start = np.random.default_rng(seed), GPT(width, layers), time.time()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(steps):
        x, begin, _ = batch(size, rng)
        loss = loss_on(net, x, begin)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
    torch.save(net.state_dict(), ROOT / "results" / f"{name}.pt")
    return f"{name}: loss {loss.item():.3f}, {sum(p.numel() for p in net.parameters()):,} weights, {time.time() - start:.0f}s"


if __name__ == "__main__":
    print("Expected time: about 6 minutes on 4 CPU cores.", flush=True)
    with ProcessPoolExecutor(3) as pool:
        for line in pool.map(train, SHAPES):
            print(line, flush=True)
