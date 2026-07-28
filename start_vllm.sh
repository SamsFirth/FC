#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${QWEN_MODEL_PATH:-/home/Users/caixinyuan/qwen3}"
SERVED_MODEL_NAME="${QWEN_SERVED_MODEL_NAME:-qwen-local}"
SERVER_HOST="${QWEN_HOST:-127.0.0.1}"
SERVER_PORT="${QWEN_PORT:-8000}"
GPU_INDEX="${QWEN_GPU:-0}"
MAX_MODEL_LEN="${QWEN_MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${QWEN_GPU_MEMORY_UTILIZATION:-0.90}"
VLLM_BIN="${VLLM_BIN:-/home/Users/caixinyuan/anaconda3/envs/shixi/bin/vllm}"

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "模型目录不存在：${MODEL_PATH}" >&2
  exit 1
fi

if [[ ! -x "${VLLM_BIN}" ]]; then
  echo "vLLM 命令不可执行：${VLLM_BIN}" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"

exec "${VLLM_BIN}" serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${SERVER_HOST}" \
  --port "${SERVER_PORT}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
