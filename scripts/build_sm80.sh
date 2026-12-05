#!/usr/bin/env bash
# Source rebuild at the reviewed upstream merge in a dedicated CUDA 13 environment.
set -euo pipefail
: "${VLLM_SRC:?Set path to an Ergo-enabled vLLM checkout}"
VLLM_COMMIT=${VLLM_COMMIT:-d6ee23fd2e8e9994ce05127c154f23822e8c1b50}
[[ "$VLLM_COMMIT" == d6ee23fd2e8e9994ce05127c154f23822e8c1b50 ]] || { echo 'Only the reviewed upstream merge is supported' >&2; exit 2; }
: "${VIRTUAL_ENV:?Activate a disposable CUDA 13 Python virtualenv first}"
cd "$VLLM_SRC"
[[ "$VLLM_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo 'Full SHA required' >&2; exit 2; }
[[ "$(git rev-parse HEAD)" == "$VLLM_COMMIT" ]] || { echo 'Checkout does not match pinned SHA' >&2; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo 'Use a clean checkout' >&2; exit 2; }
git grep -q 'ErgoForCausalLM' -- vllm || { echo 'Ergo not present in this checkout' >&2; exit 2; }
nvcc --version | grep -q 'release 13\.' || { echo 'CUDA toolkit 13.x required' >&2; exit 2; }
python -c 'import torch; assert (torch.version.cuda or "").startswith("13."), torch.version.cuda; assert torch.__version__.split("+")[0] == "2.14.0", torch.__version__'
constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT
python -c 'import importlib.metadata as m; print("\n".join(d.metadata["Name"]+"=="+d.version for d in m.distributions() if d.metadata["Name"].lower() in {"torch","torchvision","torchaudio","torchcodec","triton"}))' > "$constraints"
export TORCH_CUDA_ARCH_LIST=8.0
export VLLM_TARGET_DEVICE=cuda
export MAX_JOBS=${MAX_JOBS:-8}
# Upstream helper modifies build dependency declarations; run only in disposable checkout.
if [[ -f tools/use_existing_torch.py ]]; then
  python tools/use_existing_torch.py --prefix
elif [[ -f use_existing_torch.py ]]; then
  python use_existing_torch.py --prefix
else
  echo 'Cannot locate upstream existing-torch helper' >&2; exit 2
fi
uv pip install -c "$constraints" -r requirements/build/cuda.txt
uv pip install -c "$constraints" --no-build-isolation -e .
python -c 'import torch; from vllm import ModelRegistry; assert (torch.version.cuda or "").startswith("13."); assert "ErgoForCausalLM" in ModelRegistry.get_supported_archs()'
