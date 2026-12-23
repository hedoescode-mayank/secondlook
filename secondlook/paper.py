"""Numbers reported in PayPal's paper (arXiv 2604.19767v1), used to test theory.py.

Verified directly against https://arxiv.org/html/2604.19767v1 (Qin et al., 27 Mar 2026) — Task S1 complete.
All values in LOADS, THROUGHPUT, LATENCY_MS, and RATES match Tables 1, 2, and 3 exactly.
The paper tested 3 and 5 guesses only (and compared vLLM+EAGLE3 against NVIDIA NIM baseline).
"""
LOADS = (1, 4, 8, 16, 32)                       # simultaneous requests
THROUGHPUT = {0: (0.45, 1.70, 3.12, 5.68, 9.54), 3: (0.67, 2.51, 4.02, 6.90, 11.9), 5: (0.60, 2.07, 3.25, 5.90, 10.86)}
LATENCY_MS = {0: (2222, 2345, 2529, 2787, 3323), 3: (1495, 1586, 1978, 2294, 2665), 5: (1661, 1925, 2443, 2684, 2917)}
RATES = {3: (.354, .350, .355, .355, .353), 5: (.257, .251, .256, .254, .253)}   # accepted / drafted, temperature 0
RATES_T05 = {3: (.362, .358, .360, .362, .360), 5: (.258, .258, .257, .255, .254)}  # Table 3, temperature 0.5
ACCEPTANCE = {g: sum(r) / len(r) for g, r in RATES.items()}
ACCEPTANCE_T05 = {g: sum(r) / len(r) for g, r in RATES_T05.items()}
RAW_TOKEN_COUNTS = {                            # Table 5, Prometheus counters (50 requests per test)
    "spec3-c1-t0": {"accepted": 20914, "draft": 59057, "reported_rate": 0.354},
    "spec3-c16-t0": {"accepted": 150998, "draft": 425509, "reported_rate": 0.355},
    "spec3-c32-t0.5": {"accepted": 219920, "draft": 610623, "reported_rate": 0.360},
    "spec5-c1-t0": {"accepted": 22103, "draft": 86160, "reported_rate": 0.257},
    "spec5-c16-t0": {"accepted": 167742, "draft": 661332, "reported_rate": 0.254},
    "spec5-c32-t0.5": {"accepted": 350999, "draft": 1380759, "reported_rate": 0.254},
}
GPU_UTIL_PCT = {                                # Table 4
    0: (55.2, 81.5, 78.0, 74.4, 67.8),
    3: (50.0, 60.5, 77.8, 71.2, 63.9),
    5: (50.3, 58.5, 73.6, 69.6, 68.9),
}
SINGLE_GPU_C8 = {                               # Table 7 (note paper's delta column has arithmetic discrepancies)
    "spec_1xH100_rps": 3.19, "nim_2xH100_rps": 3.14, "paper_reported_rps_delta": 0.060,
    "spec_1xH100_mean_ms": 2292, "nim_2xH100_mean_ms": 2529, "paper_reported_mean_ms_delta": -0.044,
    "spec_1xH100_p50_ms": 2279, "nim_2xH100_p50_ms": 2485, "paper_reported_p50_ms_delta": -0.045,
}
TARGET_MS = 2000

