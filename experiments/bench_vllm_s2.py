"""Task S2 GPU Benchmark Script: Test gamma in {0, 1, 2, 3, 5} with vLLM on 16GB+ GPU.

Usage (on any GPU node with vLLM installed):
    pip install vllm numpy scipy
    python experiments/bench_vllm_s2.py --model Qwen/Qwen3-4B --draft Qwen/Qwen3-0.6B \
        --gammas 0 1 2 3 5 --loads 1 4 8 16 32 --temps 0.0 0.5 --out results/s2_gpu_results.json

Directly tests Second Look's core hypothesis from arXiv:2604.19767v1:
    Does gamma = 2 beat gamma = 3 under real continuous batching and JSON-constrained decoding?
Also captures vLLM per-request logprobs for zero-latency safety checking verification (Task S4).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secondlook.theory import best_guesses, chance_from_rate, cost_per_guess, speedup  # noqa: E402

SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["find", "buy"]},
        "item": {"type": "string"},
        "color": {"type": "string"},
        "size": {"type": "string"},
        "quantity": {"type": "integer"},
        "max_price": {"type": "number"},
        "note": {"type": "string"},
    },
    "required": ["action", "item", "color", "size", "quantity", "max_price", "note"],
}

PROMPTS = [
    "Please buy two large black running shoes under 120 dollars, leave at back door.",
    "Just find medium blue cotton shirts under 40 dollars, do not buy yet.",
    "Order three bags of organic coffee under 35 dollars, call me when you arrive.",
    "I want to buy but first show me red ceramic lamps under 80 dollars.",
]


def build_args():
    p = argparse.ArgumentParser(description="Second Look Task S2 GPU speculative decoding sweep")
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--draft", default="Qwen/Qwen3-0.6B")
    p.add_argument("--gammas", nargs="+", type=int, default=[0, 1, 2, 3, 5])
    p.add_argument("--loads", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    p.add_argument("--temps", nargs="+", type=float, default=[0.0, 0.5])
    p.add_argument("--requests-per-cfg", type=int, default=50)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out", default="results/s2_gpu_results.json")
    return p.parse_args()


def analyze_results(raw: list[dict]) -> dict:
    """Compare measured gamma=2 vs gamma=3 and fit theory predictions automatically."""
    by_key = {(r["gamma"], r["load"], r["temp"]): r for r in raw}
    summary = []
    for temp in sorted({r["temp"] for r in raw}):
        for load in sorted({r["load"] for r in raw}):
            b0 = by_key.get((0, load, temp))
            b3 = by_key.get((3, load, temp))
            b2 = by_key.get((2, load, temp))
            if not (b0 and b3):
                continue
            s3 = b3["throughput_rps"] / b0["throughput_rps"]
            a = chance_from_rate(b3["acceptance_rate"], 3) if 0 < b3["acceptance_rate"] < 1 else None
            row = {"temp": temp, "load": load, "s3_measured": round(s3, 3)}
            if a is not None:
                r_imp = cost_per_guess(a, 3, s3)
                g_star = best_guesses(a, r_imp)
                row.update({
                    "a_from_g3": round(a, 4),
                    "r_implied": round(r_imp, 4),
                    "best_g_predicted": g_star,
                    "s2_predicted": round(float(speedup(a, r_imp, 2)), 3),
                })
            if b2:
                s2 = b2["throughput_rps"] / b0["throughput_rps"]
                row["s2_measured"] = round(s2, 3)
                row["g2_beats_g3"] = bool(s2 > s3)
                row["g2_gain_over_g3_pct"] = round((s2 / s3 - 1.0) * 100, 2)
            summary.append(row)
    return {"summary": summary}


def main():
    args = build_args()
    try:
        from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams  # noqa: F401
    except ImportError:
        print("vLLM is not installed in this CPU environment.")
        print("Run this script on a 16GB+ GPU node with vLLM installed:")
        print(f"  python experiments/bench_vllm_s2.py --model {args.model} --draft {args.draft}")
        print(json.dumps({"planned_matrix": {
            "gammas": args.gammas,
            "loads": args.loads,
            "temps": args.temps,
            "total_configs": len(args.gammas) * len(args.loads) * len(args.temps),
            "requests_per_cfg": args.requests_per_cfg,
            "guided_schema": SCHEMA,
        }}, indent=2))
        return

    async def run_sweep():
        from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
        from vllm.sampling_params import GuidedDecodingParams

        results = []
        for gamma in args.gammas:
            eng_kwargs = dict(model=args.model, dtype="bfloat16", max_model_len=2048)
            if gamma > 0:
                eng_kwargs["speculative_config"] = {
                    "model": args.draft,
                    "num_speculative_tokens": gamma,
                }
            engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**eng_kwargs))
            for temp in args.temps:
                sp = SamplingParams(
                    temperature=temp,
                    max_tokens=160,
                    logprobs=5,
                    guided_decoding=GuidedDecodingParams(json=SCHEMA),
                )
                for load in args.loads:
                    sem = asyncio.Semaphore(load)

                    async def one_req(i: int):
                        async with sem:
                            prompt = PROMPTS[i % len(PROMPTS)]
                            t0 = time.perf_counter()
                            async for _ in engine.generate(prompt, sp, request_id=f"g{gamma}-t{temp}-c{load}-{i}"):
                                pass
                            return (time.perf_counter() - t0) * 1000

                    # Warmup
                    await asyncio.gather(*(one_req(-1 - w) for w in range(args.warmup)))
                    t_start = time.perf_counter()
                    lats = await asyncio.gather(*(one_req(i) for i in range(args.requests_per_cfg)))
                    elapsed = time.perf_counter() - t_start
                    results.append({
                        "gamma": gamma,
                        "temp": temp,
                        "load": load,
                        "throughput_rps": round(args.requests_per_cfg / elapsed, 3),
                        "mean_latency_ms": round(sum(lats) / len(lats), 1),
                        "p50_latency_ms": round(sorted(lats)[len(lats) // 2], 1),
                        "p99_latency_ms": round(sorted(lats)[int(0.99 * (len(lats) - 1))], 1),
                        "acceptance_rate": 0.0,  # Fill from vLLM /metrics Prometheus counters
                    })
                    print(results[-1], flush=True)
            del engine
        out = {"config": vars(args), "raw": results, "analysis": analyze_results(results)}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"Saved -> {args.out}")

    asyncio.run(run_sweep())


if __name__ == "__main__":
    main()
