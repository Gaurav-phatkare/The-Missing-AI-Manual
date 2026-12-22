#!/usr/bin/env bash
# Start vLLM with Qwen3-0.6B, sized for the 4 GB RTX 3050 laptop GPU.
# Run inside WSL: bash scripts/vllm_serve_qwen3.sh [extra vllm args]
# Expects vLLM installed in ~/vllm-lab/.venv (python -m venv .venv && pip install vllm).
# The log goes to logs/vllm-serve.log in this repo; stop with: pkill -f "vllm serve"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$REPO/logs"
cd ~/vllm-lab && . .venv/bin/activate
# --kv-cache-memory-bytes 1797373830 (1.67 GiB) is the size vLLM itself suggested for this GPU at 0.77
# utilization: about 15,600 tokens of cache instead of the 5,120 its extensible cache commits by default.
exec vllm serve Qwen/Qwen3-0.6B \
  --gpu-memory-utilization 0.77 \
  --kv-cache-memory-bytes 1797373830 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 2048 \
  --enforce-eager \
  --max-model-len 4096 \
  --port 8000 "$@" > "$REPO/logs/vllm-serve.log" 2>&1
