#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Validate model mount before expensive downloads/builds.
if [[ "${KERNEL_ONLY:-0}" != 1 ]]; then
  : "${HOST_MODEL_DIR:?Set host path to the same pinned local model on each node}"
  [[ -d "$HOST_MODEL_DIR" ]] || { echo 'HOST_MODEL_DIR missing' >&2; exit 2; }
fi
# Automatically prepare a locked CUDA13 runtime unless an explicit immutable image is supplied.
if [[ -z "${IMAGE:-}" ]]; then
  IMAGE="$(python3 scripts/prepare_runtime.py)"
fi
export IMAGE
[[ "$IMAGE" =~ @sha256:[a-f0-9]{64}$ || "$IMAGE" =~ ^sha256:[a-f0-9]{64}$ ]] || { echo 'Use immutable registry digest or local image ID' >&2; exit 2; }
# Canonical ID also makes registry and local-archive runs comparable.
if [[ "$IMAGE" == *@sha256:* ]] && ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker pull "$IMAGE" >&2
fi
IMAGE_ID="$(docker image inspect "$IMAGE" --format '{{.Id}}')"
[[ "$IMAGE_ID" =~ ^sha256:[a-f0-9]{64}$ ]] || exit 2
args=(--rm --init --gpus all --ipc=host --network host
      -v "$PWD:/work" -w /work --entrypoint /bin/bash
      -e "ERGO_IMAGE_ID=$IMAGE_ID")
if [[ "${KERNEL_ONLY:-0}" != 1 ]]; then
  [[ -d "$HOST_MODEL_DIR" ]] || { echo 'HOST_MODEL_DIR missing' >&2; exit 2; }
  args+=(-v "$HOST_MODEL_DIR:/weights/ergo:ro" -e MODEL_DIR=/weights/ergo)
fi
for var in HEAD_ADDR NODE_RANK NNODES NET_IFACE NCCL_DEBUG NCCL_IB_HCA NCCL_IB_DISABLE TP MAX_MODEL_LEN MAX_NUM_SEQS MAX_BATCHED_TOKENS GPU_MEMORY_UTILIZATION API_HOST API_PORT DP_RPC_PORT TOOLS DRY_RUN VLLM_USE_RUST_FRONTEND VLLM_API_KEY QUALIFY_ID FULL_HASH PRODUCTION_SHAPES ALL_LOCAL_GPUS KERNEL_ONLY STARTUP_TIMEOUT NCCL_PORT BENCH_CONCURRENCIES BENCH_REQUESTS SESSION_TIMEOUT HF_HUB_OFFLINE TRANSFORMERS_OFFLINE ERGO_AUTOTUNE ERGO_OPT_PROFILE ERGO_QDQ_FAST_ROUND ERGO_QDQ_ADAPTIVE_TILE ERGO_FUSE_RELU2_QDQ; do
  if [[ -v "$var" ]]; then args+=(-e "$var"); fi
done
# Only expose RDMA devices if explicitly requested and present.
if [[ "${ENABLE_RDMA:-0}" == 1 ]]; then
  [[ -d /dev/infiniband ]] || { echo 'RDMA devices missing' >&2; exit 2; }
  args+=(--device /dev/infiniband --ulimit memlock=-1:-1)
fi
if [[ $# == 0 ]]; then set -- scripts/serve.sh; fi
exec docker run "${args[@]}" "$IMAGE_ID" "$@"
