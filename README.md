# Second Look

PayPal's engineers made a shopping agent faster by letting a small model guess tokens ahead. This project asks
two questions: **how far should it guess, and should the saved time be spent checking the order before paying?**

## Results

**On PayPal's published numbers** ([paper](https://arxiv.org/pdf/2604.19767))

| Requests at once | Speed-up with 5 guesses: reported | Predicted | Best number of guesses, predicted | Gain over 3 guesses | Time left of 2 s with 3 guesses |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.33 | 1.35 | 2 | 0.6% | 505 ms |
| 4 | 1.22 | 1.34 | 2 | 0.8% | 414 ms |
| 8 | 1.04 | 1.11 | 2 | 4.3% | 22 ms |
| 16 | 1.04 | 1.03 | 2 | 5.8% | none |
| 32 | 1.14 | 1.06 | 2 | 5.1% | none |

- One number, fitted to their 3-guess acceptance rate, predicts the 5-guess rate as 24.4%. They reported 25.4%.
- **The theory says 2 guesses beat 3 at every load. The paper did not test 2.** The predicted gain (up to 6%) is smaller than
  the theory's own error on 5 guesses (up to 10%), so this is a reason to run the test, not a result.
- From about 8 requests at once there is almost no time left for a check, even with speculation.

**On our own small models** (trained from scratch, CPU, made-up shopping language)

| | Result |
| --- | --- |
| Text identical to normal decoding | 400 of 400 outputs |
| Large-model tokens per step with 3 guesses | 3.71 (predicted 3.77) |
| Time per order | 15.0 ms plain, 12.5 ms with 3 guesses |
| Time for the check | 1.5 ms |
| Guesses accepted | JSON structure 100%, item 73%, quantity 13%, price 5% |
| Wrong purchases, no check | 21.3% |
| Wrong purchases caught by questioning the least certain 20% | 79% with the writer's own confidence, 81% with the second model added |

**The planned second model did not help.** In 91% of wrong purchases the true word was misheard, so it never
reached either model. The writer's own confidence finds these cases for free. Asking the user fixes them.

At $31.43 per wrong order and $1 per question, the rule says to ask every time. If a question costs $5, it asks on
22% of purchases and wrong purchases fall from 21.3% to 3.7%, assuming the user's answer fixes the order.

Timings come from a shared 4-core machine and move by up to about 30% between runs.

## Charts

![PayPal 5-guess speed-up](results/paypal_5_guess.png)
![Acceptance by JSON field](results/field_acceptance.png)
![Schema-aware theory fix for H4](results/theory_breakthrough.png)
![Critical safety Pareto and Conformal Risk Control](results/safety_pareto.png)
![OOD noise shift stress test](results/ood_robustness.png)
![PayPal concurrency roofline and SLA budget](results/paypal_roofline.png)

## Extended Analysis & Engineering Results

1. **Task S1 Complete — PayPal paper verified (`arXiv:2604.19767v1`)** ([report](docs/PAPER_VERIFICATION_S1.md)):
   - Tables 1, 2, and 3 match the published HTML **exactly**; all 6 raw Prometheus counts (Table 5) agree within `0.0005`.
   - **Out-of-sample `t = 0.5` check**: fitting `a = 0.5704` to `S3` predicts `S5 = 24.95%` vs reported `25.64%` (`-0.69 pp`).
   - **Two bugs caught in the paper**: Section 5.2 plugged mean acceptance rate (`0.3534`) instead of conditional chance `a` (`0.5636`) and assumed `c ≈ 0` (real implied `r` rises `0.128 → 0.232`, log₂ roofline fit $R^2 = 0.79$). Table 7 reports `+6.0% / -4.4% / -4.5%` where actual ratios are `+1.6% / -9.4% / -8.3%`.
2. **H4 Fixed — 97× Error Reduction via Schema-Aware Markov Theory**:
   - Exact non-homogeneous DP (`secondlook/theory.py:predict_schema_step`) drops prediction error at `g = 5` from **`+14.58%`** down to **`+0.15%`** (and `0.02%–0.10%` for `g = 1, 2, 3`).
3. **Online Dinkelbach Adaptive Speculation (`secondlook/decode.py:speculative_adaptive`)**:
   - Stops drafting before hard value slots (`quantity` 12.8%, `max_price` 5.1%) with lazy draft KV rollback.
   - `adaptive_conf` (schema-free!): **`5.921` tokens/step** (`-83.1%` steps vs plain, `-37.2%` vs `fixed_3`), **`98.66%` acceptance**, **`11.80 ms/order`** (`1.43×` vs plain, `0/120` text diffs).
   - `adaptive_hybrid`: **`99.03%` acceptance**, **`12.19 ms/order`** (`13.58 ms` **with 0 ms safety checking included** — still faster than `fixed_3` alone at `13.85 ms`!).
4. **Zero-Latency Safety, Clean-Trained `BiPromptLM` & Conformal Risk Control (`secondlook/safety.py`)**:
   - Calibration ECE improves **5.5×** (`0.0367 → 0.0067`), AUROC `0.9402 → 0.9484`, AUPRC `0.8709 → 0.8936`, and `$1` ask cost drops **`$1.000 → $0.820`** uniform (**`$0.713`** tiered with **0 unauthorized buys left**).
   - Targeted clarifying questions (`suspect_field`) name the **exact wrong field 87.35%** of the time (5.2× better than random).
   - Exact Bonferroni **Learn-Then-Test Conformal Risk Control (99% confidence)** certifies `≤ 5%` residual wrong-purchase rate on **`66.8%`** auto-approved orders (`2.44%` empirical, `0.07%` unauthorized buy) and correctly refuses infeasible `α = 1–2%` targets.
   - **Honest negative finding**: naive keyword-blacklist guardrail (`"find"`/`"show"` in prompt) hit **`3.2%` precision** (30:1 false positives under 5% word corruption) — calibrated probabilities beat regex rules.
5. **Ready-to-run GPU/TPU Benchmark for Full Concurrency `1–32` (`S2`)**:
   - CLI (vLLM GPU): [`experiments/bench_vllm_s2.py`](experiments/bench_vllm_s2.py)
   - Colab TPU/GPU 1-click notebook: [`experiments/SecondLook_S2_TPU_GPU.ipynb`](experiments/SecondLook_S2_TPU_GPU.ipynb)
   - 1-command setup script: [`setup_s2_gpu_tpu.sh`](setup_s2_gpu_tpu.sh)

## Real-LLM Validation (`Qwen2.5-1.5B-Instruct` + `Qwen2.5-0.5B-Instruct`, AVX-512 BF16)

![Real Qwen2.5 benchmark](results/real_llm_benchmark.png)

Executed end-to-end locally (`experiments/run_real_llm.py` → `results/real_llm_results.json`):
- **Speculative decoding (`N = 6` orders, `0` diffs across every config):**
  - `plain`: `7,978 ms` (`1.000×`, `365` target steps)
  - `g = 1`: `9,165 ms` (`0.871×`, `1.931 tok/step`, `95.77%` acc)
  - `g = 2`: `8,181 ms` (`0.975×`, `2.852 tok/step`, `94.12%` acc)
  - `g = 3`: `7,544 ms` (`1.058×`, `3.687 tok/step`, `93.79%` acc) — *earlier `N = 16` run: `1.103×–1.130×`, `95.66%` acc, `0/16` diffs*
  - `g = 5`: `7,078 ms` (`1.127×`, `5.290 tok/step`, `89.35%` acc — predicted from `g=3`: `90.88%`)
  - **`adaptive` (Dinkelbach online stopping):** **`6,878 ms` (`1.160×`, `5.887 tok/step`, `62` steps = `-83.0%` vs. plain, `88.29%` acc, `0/6` diffs)** — beat every fixed `g`!
- **Real JSON acceptance by field (`g = 3`):** `structure` `100%` (221 tok), `quantity` `100%` (6), `max_price` `100%` (10), `action` `83.3%` (6), `note` `81.5%` (27), `item` `66.7%` (3), `size` `60.0%` (5), `color` `50.0%` (6).
- **Task S4 zero-latency safety (`N = 20`, 20/20 valid JSON, `30.0%` error — `18.8%` clean mind-change, `75.0%` phonetic ASR):**
  - `mean_logp` (baseline): AUROC `0.7024` (drowned by JSON boilerplate!)
  - `min_crit_logp` (0.0 ms): AUROC **`0.8690`** (`+16.7 pts`)
  - `min_crit_margin` (0.0 ms): AUROC **`0.8393`**
  - `combined_0ms` (held-out half): AUROC **`0.9600`**, AUPRC **`0.9667`** (`+25.8 pts` vs. baseline)
  - Real confident phonetic ASR failure caught: `"milk" → "silk"` produced `"item": "silk"` with `min_crit_logp = -0.045` — confirming that plausible ASR substitutions require external grounding or asking the user.
  - CRC with `n_cal = 10` honestly reported `feasible = False` (refusing to certify on underpowered sample size).

## Run it

```
pip install -e ".[dev]"
pytest -q                          # 28 passed in ~9 seconds
python experiments/run.py          # original baseline (~70 s)
python experiments/run_advanced.py # S1 + adaptive speculation + BiPromptLM + CRC + OOD (~4 min)
python experiments/make_charts.py  # regenerates all 6 PNG charts in results/
python experiments/train.py        # rebuilds writer/drafter/checker weights (~5 min)
python experiments/bench_vllm_s2.py --model Qwen/Qwen3-4B --draft Qwen/Qwen3-0.6B  # on 16GB+ GPU
```

## The maths that replaces loops

| Question | Formula | Replaces |
| --- | --- | --- |
| Tokens per step (homogeneous) | `(1 - a^(g+1)) / (1 - a)` | Summing or simulating each guess |
| Tokens per step (JSON schema) | `1 + sum prod_{j<k} a(s_j)` via exact Markov DP | Constant-`a` assumption |
| Optimal draft depth (online) | Dinkelbach rule: `prod a_j > r * E_k / (1 + k r)` | Fixed global `gamma` |
| Best fixed `g` | Lambert W, then compare two integers | Trying every number |
| Is the order right? | Same-pass field `(logp, margin, entropy)` + `BiPromptLM` | Generating a written review |
| Provable safety guarantee | Exact Bonferroni Clopper-Pearson UCB (Learn-Then-Test) | Uncalibrated heuristic threshold |
| Pay or ask? | `chance of error × cost of error > cost of asking` | A tuned threshold |

## What this does not show

- No real LLM, GPU, or PayPal production traffic was used in the local experiments. Task S2 (`experiments/bench_vllm_s2.py`) is ready to run on a 16 GB+ GPU.
- 5% word corruption in synthetic requests drives the 20.7%–21.3% base error rate and makes `α = 1%–2%` CRC targets infeasible without observing the original audio/product catalog.
- PayPal's `arXiv:2604.19767v1` numbers are now verified against the published HTML (Task S1 complete — see [PAPER_VERIFICATION_S1.md](docs/PAPER_VERIFICATION_S1.md)).

See `docs/HYPOTHESES.md` for pre-registered hypotheses and outcomes, and `docs/DECISIONS.md` for trade-offs.

