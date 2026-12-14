#!/usr/bin/env bash
# Serve MiniMax M3.1 Flash with vLLM on one 4-GPU node: vLLM's defaults plus the
# model's tool-call and reasoning parsers and DSpark speculative decoding.
#
# Run inside the vLLM image (vllm/vllm-openai:minimax-m31-flash; vLLM >= 0.33).
# Extra arguments are appended to `vllm serve`, e.g. --max-model-len 262144.
#
#   MODEL_DIR=/path/to/MiniMax-M3.1-Flash ./serve_minimax_vllm.sh
#
#   TP=4            tensor-parallel size
#   SPEC_DECODE=1   built-in DSpark speculative decoding; 0 disables it (same
#                   score, about 1.5x longer per OSWorld pass)
#   PORT=8000
#
# The official recipe (https://recipes.vllm.ai/MiniMaxAI/MiniMax-M3.1-Flash,
# single_node_tp) adds --block-size 128, --disable-hybrid-kv-cache-manager,
# --kv-cache-dtype nvfp4, an --attention-config with NVFP4 indexer cache and
# prefill query quantization, FULL_AND_PIECEWISE CUDA graphs (vLLM's default
# here) and a tuned DSpark config. The OSWorld score is the same without them
# (README); they triple the KV-cache capacity (13.3M tokens vs 4.2M), which 32
# desktops do not need. Append them for a throughput run.
#
# Image input must stay enabled (the OSWorld agent sends screenshots): do not use
# --language-model-only or the recipe's text_only feature. The CUA-Lite service
# needs a context of at least 131072 tokens (vLLM's default for this model).
set -euo pipefail

: "${MODEL_DIR:?set MODEL_DIR to the MiniMax-M3.1-Flash checkpoint directory}"
TP="${TP:-4}"
PORT="${PORT:-8000}"
SPEC_DECODE="${SPEC_DECODE:-1}"

spec_args=()
if [[ "${SPEC_DECODE}" == 1 ]]; then
  spec_args=(--speculative-config '{"method":"dspark","num_speculative_tokens":7}')
fi

export VLLM_FLOAT32_MATMUL_PRECISION=high
exec vllm serve "${MODEL_DIR}" \
  --served-model-name MiniMaxAI/MiniMax-M3.1-Flash \
  --tensor-parallel-size "${TP}" \
  --tool-call-parser minimax_m3 \
  --enable-auto-tool-choice \
  --reasoning-parser minimax_m3 \
  "${spec_args[@]}" \
  --enable-prompt-tokens-details \
  --host 0.0.0.0 \
  --port "${PORT}" \
  "$@"
