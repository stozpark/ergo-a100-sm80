#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${HEAD_ADDR:?Set HEAD_ADDR to the head node reachable private IP}"
: "${MODEL_DIR:?Set MODEL_DIR to the identical local pinned snapshot on every node}"
: "${NODE_RANK:?Set NODE_RANK to 0 or 1 (0 for single-node)}"
NNODES=${NNODES:-2}
[[ "$NNODES" == 1 || "$NNODES" == 2 ]] || { echo 'NNODES must be 1 or 2' >&2; exit 2; }
mkdir -p reports
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export VLLM_USE_RUST_FRONTEND=${VLLM_USE_RUST_FRONTEND:-0}
# Use the actual cluster interface, if specified. Never guess an interface.
if [[ -n "${NET_IFACE:-}" ]]; then
  export GLOO_SOCKET_IFNAME="$NET_IFACE" NCCL_SOCKET_IFNAME="=$NET_IFACE"
fi
args=(--node "$NODE_RANK" --nodes "$NNODES" --head "$HEAD_ADDR" --model "$MODEL_DIR"
      --tp "${TP:-4}" --length "${MAX_MODEL_LEN:-8192}" --seqs "${MAX_NUM_SEQS:-2}"
      --batched "${MAX_BATCHED_TOKENS:-1024}" --util "${GPU_MEMORY_UTILIZATION:-0.85}"
      --port "${API_PORT:-8000}" --rpc "${DP_RPC_PORT:-13345}")
if [[ "${TOOLS:-0}" == 1 ]]; then args+=(--tools); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  exec python scripts/plan.py "${args[@]}"
fi
# Integrated qualification has already completed these steps in the same container.
if [[ "${ERGO_QUALIFIED_PREFLIGHT:-0}" != 1 ]]; then
  python scripts/preflight.py --gpus "$((16 / NNODES))" --model "$MODEL_DIR" --report "reports/preflight-node${NODE_RANK}.json"
fi
python scripts/patch_sm80_qdq.py --apply
python scripts/patch_sm80_guard.py --apply
python scripts/patch_sm80_fusion.py --apply
export ERGO_SM80_REQUIRE_MARLIN=1
export VLLM_STRICT_QUANT_SCHEME=0
# Pipefail preserves a failed server's exit status. No automatic retry or fallback.
python -u scripts/plan.py "${args[@]}" --exec 2>&1 | tee "${SERVE_LOG:-reports/serve-node${NODE_RANK}.log}"
