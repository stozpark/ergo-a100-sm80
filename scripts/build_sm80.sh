#!/usr/bin/env bash
# Optional source rebuild in a dedicated CUDA 13 environment; no source changes.
set -euo pipefail
: "${VLLM_SRC:?Set path to an Ergo-enabled vLLM checkout}"
: "${VLLM_COMMIT:?Set the full reviewed upstream commit SHA}"
: "${VIRTUAL_ENV:?Activate a disposable CUDA 13 Python virtualenv first}"
cd "$VLLM_SRC"
[[ "$VLLM_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo 'Full SHA required' >&2; exit 2; }
[[ "$(git rev-parse HEAD)" == "$VLLM_COMMIT" ]] || { echo 'Checkout does not match pinned SHA' >&2; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo 'Use a clean checkout' >&2; exit 2; }
git grep -q 'ErgoForCausalLM' -- vllm || { echo 'Ergo not present in this checkout' >&2; exit 2; }
nvcc --version | grep -q 'release 13\.' || { echo 'CUDA toolkit 13.x required' >&2; exit 2; }
python -c 'import torch; assert (torch.version.cuda or "").startswith("13."), torch.version.cuda'
export TORCH_CUDA_ARCH_LIST=8.0
export VLLM_TARGET_DEVICE=cuda
export MAX_JOBS=${MAX_JOBS:-8}
# Upstream helper modifies build dependency declarations; run only in disposable checkout.
if [[ -f tools/use_existing_torch.py ]]; then
  python tools/use_existing_torch.py
elif [[ -f use_existing_torch.py ]]; then
  python use_existing_torch.py
else
  echo 'Cannot locate upstream existing-torch helper' >&2; exit 2
fi
uv pip install -r requirements/build/cuda.txt
uv pip install --no-build-isolation -e .
