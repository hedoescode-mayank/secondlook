#!/usr/bin/env bash
# One-command setup for full concurrency (1..32) Task S2 on any GPU node (vLLM) or TPU node (PyTorch/XLA).
set -euo pipefail

echo "=== Second Look S2 Environment Setup ==="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Detected NVIDIA GPU:"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  pip install -e ".[dev]" "vllm>=0.7.3" "transformers>=4.49" "accelerate>=1.0"
  echo ""
  echo "Ready! Run full PayPal-style concurrency sweep:"
  echo "  python experiments/bench_vllm_s2.py --model Qwen/Qwen3-4B --draft Qwen/Qwen3-0.6B --gammas 0 1 2 3 5 --loads 1 4 8 16 32 --temps 0.0 0.5"
else
  echo "No NVIDIA GPU detected -> setting up PyTorch/Transformers CPU or TPU path."
  pip install -e ".[dev]" "transformers>=4.49" "accelerate>=1.0"
  echo ""
  echo "Ready! Run local real-LLM benchmark:"
  echo "  python experiments/run_real_llm.py"
  echo "Or upload experiments/SecondLook_S2_TPU_GPU.ipynb to Google Colab (TPU v5e-1 / L4 GPU)."
fi
