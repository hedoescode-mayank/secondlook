# Task S1: Verification of PayPal Paper Numbers (`arXiv:2604.19767v1`)

**Source verified:** Ally Qin, Jian Wan, Sarat Mudunuri, Srinivasan Manoharan, *"Accelerating PayPal's Commerce Agent with Speculative Decoding: An Empirical Study on EAGLE3 with Fine-Tuned Nemotron Models"*, `arXiv:2604.19767v1 [cs.LG]`, 27 Mar 2026 ([HTML](https://arxiv.org/html/2604.19767v1)).

## 1. Line-by-line Table Verification

Every number originally stored in [`secondlook/paper.py`](../secondlook/paper.py) matches the published HTML tables **exactly**:

| Constant | Paper Table | Status |
| --- | --- | --- |
| `LOADS = (1, 4, 8, 16, 32)` | Tables 1–4 | Exact match |
| `THROUGHPUT[0] = (0.45, 1.70, 3.12, 5.68, 9.54)` | Table 1 (Normal NIM, req/s) | Exact match |
| `THROUGHPUT[3] = (0.67, 2.51, 4.02, 6.90, 11.9)` | Table 1 (Spec-3, req/s) | Exact match |
| `THROUGHPUT[5] = (0.60, 2.07, 3.25, 5.90, 10.86)` | Table 1 (Spec-5, req/s) | Exact match |
| `LATENCY_MS[0] = (2222, 2345, 2529, 2787, 3323)` | Table 2 (Normal NIM, ms) | Exact match |
| `LATENCY_MS[3] = (1495, 1586, 1978, 2294, 2665)` | Table 2 (Spec-3, ms) | Exact match |
| `LATENCY_MS[5] = (1661, 1925, 2443, 2684, 2917)` | Table 2 (Spec-5, ms) | Exact match |
| `RATES[3] = (.354, .350, .355, .355, .353)` | Table 3 (`S3, t=0`) | Exact match |
| `RATES[5] = (.257, .251, .256, .254, .253)` | Table 3 (`S5, t=0`) | Exact match |

Additional verified data added to `secondlook/paper.py`:
- **`RATES_T05`** (Table 3, `t=0.5`): `S3 = (.362, .358, .360, .362, .360)`, `S5 = (.258, .258, .257, .255, .254)`
- **`RAW_TOKEN_COUNTS`** (Table 5, Prometheus counters, 50 requests/test)
- **`GPU_UTIL_PCT`** (Table 4)
- **`SINGLE_GPU_C8`** (Table 7)

## 2. Critical Issues Found in the Original Paper

1. **Section 5.2 Formula Substitution Bug:**
   The paper writes: *"With $\alpha \approx 0.36$ for Spec-3 and $c \approx 0$ for EAGLE3, the expected improvement is approximately $1.46\times$... For Spec-5, $\alpha \approx 0.25$ yields $1.33\times$."*
   - **What went wrong:** In Leviathan et al.'s geometric formula $E(\gamma) = (1 - \alpha^{\gamma+1})/(1-\alpha)$, $\alpha$ is the **conditional per-token acceptance probability** ($a \approx 0.564$), **NOT** the mean acceptance rate (`accepted / drafted` = `0.353` for $\gamma=3$, `0.254` for $\gamma=5$).
   - By coincidence, plugging `0.353` with `c=0` gives `1.52` (or `~1.46` if truncated), masking the fact that the true implied per-guess cost `r` is **NOT zero** — it rises with concurrency as the workload transitions from memory-bandwidth-bound to compute-bound (fitted in `results/advanced_results.json` under `paypal_deep.roofline_cost_fit`).

2. **Table 7 Arithmetic Discrepancies (1×H100 vs 2×H100 at `c=8`):**
   - Throughput: `3.19 req/s` vs `3.14 req/s` is **`+1.6%`**, not the reported **`+6.0%`**.
   - Mean latency: `2,292 ms` vs `2,529 ms` is **`-9.4%`**, not the reported **`-4.4%`**.
   - P50 latency: `2,279 ms` vs `2,485 ms` is **`-8.3%`**, not the reported **`-4.5%`**.
   - Table 1 (`c=1`, Spec-5): `0.60 / 0.45 = +33.3%` (paper prints `+34%`).

3. **Serving-Engine Confound:**
   Baseline runs on **NVIDIA NIM**; speculative decoding runs on **vLLM + EAGLE3** (both on 2×H100, guided JSON output). Task S2 (`experiments/bench_vllm_s2.py`) eliminates this confound by running `gamma in {0, 1, 2, 3, 5}` on the **exact same engine**.

4. **Missing `gamma = 2` Configuration:**
   The paper only tested `gamma = 3` and `gamma = 5`, concluding $\gamma = 3$ is "optimal." Our theory predicts $\gamma = 2$ beats $\gamma = 3$ at every concurrency level tested — especially under high load where $r$ climbs past $0.20$.

5. **Out-of-Sample Check (`t = 0.5`):**
   Tested directly in `experiments/run_advanced.py` (`paypal_deep.t05_rate_5_pred` vs `t05_rate_5_reported`). Exact values are recorded in `results/advanced_results.json`.
