# Amazon Ergo on A100 SM80 / CUDA 13

**Status: experimental bring-up harness, not a completed or GPU-validated port.**

Target: 16 x A100 80GB (SM80), CUDA 13.x, original Amazon-FMR/Ergo MXFP4
checkpoint. Initial topology is two 8-GPU nodes. A single 16-GPU node is
also accepted. No model weights, credentials or upstream source are shipped.

## Why this path

The day-0 vLLM H200 path uses Marlin W4A16 with fused Triton MXFP8
activation quantize/dequantize (QDQ). General vLLM Marlin MXFP4 supports
Ampere, but that does **not** establish support for Ergo's special
non-gated ReLU-squared experts and per-expert RMSNorm. The exact Ergo
implementation and its architecture dispatch must be inspected before
changing any kernel or capability check. Avoid Blackwell DeepGEMM MegaMoE,
FlashInfer XQA, native FP8/FP4, FP8 KV, DSpark and CUDA Graph initially.

Use TP4 x DP4 x EP16, derived from the H200 TP4 x DP2 x EP8 recipe. Each
node hosts two DP ranks and eight expert ranks. EP16 shards 256 experts
across all GPUs (16 routed experts/rank/layer). Attention and shared weights
are replicated across DP groups; 626 GB / 16 is only a lower bound on actual
per-GPU weight memory. All-gather/reduce-scatter uses NCCL instead of relying
on Hopper/Blackwell-specific expert dispatch. TP8 x DP2 x EP16 is a secondary
configuration (TP=8). TP8 x PP2 is intentionally not assumed to work until
Ergo's pipeline support is established.

## 0. Reproducibility and prerequisites

- CUDA 13.x runtime and build toolkit when building; confirm torch.version.cuda,
  not just the CUDA version displayed by nvidia-smi. R580 or newer driver
  is the minimum CUDA 13 family branch; exact minor-version features and PTX
  can require a newer driver. Do not downgrade to CUDA 12.x.
- Identical GPU model, image digest and model snapshot revision on all nodes.
- Private, mutually reachable cluster network (prefer IB/RoCE); allow rendezvous,
  RPC and NCCL transport traffic between nodes. No internet exposure for cluster ports.
- At least 626 GB of storage plus filesystem/cache headroom on each node or
  shared storage; plan for extra RAM and temporary workspace during weight
  loading/repacking. No automatic downloads occur when launching.

On a dedicated server, pull the official day-0 image, then record its digest:

~~~bash
docker pull vllm/vllm-openai:amazon-fmr-ergo
docker image inspect vllm/vllm-openai:amazon-fmr-ergo --format '{{index .RepoDigests 0}}'
# Set IMAGE to the same digest on both nodes.
export IMAGE='vllm/vllm-openai@sha256:<actual-digest>'
~~~

Inspect runtime first, before acquiring hundreds of GB of weights:

~~~bash
docker run --rm --gpus all --entrypoint python "$IMAGE" -c \
 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list()); assert (torch.version.cuda or "").startswith("13.")'
~~~

If the release image is not CUDA 13.x or does not contain SM80-compatible
kernels, use the reviewed source-build path in scripts/build_sm80.sh.
The public main branch was not confirmed to include Ergo on 2026-12-04;
obtain the exact Ergo-enabled source revision from the official build first.
Never substitute an arbitrary older vLLM release or invent an upstream SHA.

Use a verified Hugging Face revision, not mutable main, for the actual
download. Review the model license and confirm local disk capacity:

~~~bash
# With huggingface_hub installed in an environment with network access:
python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("Amazon-FMR/Ergo").sha)'
export MODEL_REV='<actual-full-HF-revision>'
export HOST_MODEL_DIR=/path/to/ergo-mxfp4
hf download Amazon-FMR/Ergo --revision "$MODEL_REV" --local-dir "$HOST_MODEL_DIR"
~~~

Repeat the same pinned download or transfer the identical snapshot to both
nodes; do not treat the existence/size check as a full cryptographic checksum.
For replicated local storage, compare the full checkpoint hashes if feasible.

## 1. Source and environment checks

On each node (replace all placeholder values with your own):

~~~bash
export HEAD_ADDR=10.0.0.10  # example only: head node's private IP
export NODE_RANK=0        # use 1 on second node
export NNODES=2
export NET_IFACE=eth0     # example only: correct reachable cluster interface
export HOST_MODEL_DIR=/path/to/ergo-mxfp4
export IMAGE='vllm/vllm-openai@sha256:<actual-digest>'

scripts/container.sh -c 'python scripts/preflight.py --gpus 8 --model "$MODEL_DIR" --report "reports/preflight-node${NODE_RANK}.json"'
scripts/container.sh -c 'python scripts/audit_source.py --out "reports/source-audit-node${NODE_RANK}.json"'
~~~

For one 16-GPU node use NNODES=1, NODE_RANK=0 and --gpus 16.
If IB/RoCE devices must be passed to the container, set ENABLE_RDMA=1 and
configure the actual HCAs; do not blindly set NCCL_IB_DISABLE or use privileged mode.
The source audit locates relevant implementation lines and records SHA256
hashes. It is an inventory, **not** a proof of compatibility.

## 2. Verify collective communication

Run on both nodes (same address, port, image, and topology):

~~~bash
scripts/container.sh -c 'export GLOO_SOCKET_IFNAME="$NET_IFACE" NCCL_SOCKET_IFNAME="=$NET_IFACE"; torchrun --nnodes "$NNODES" --nproc-per-node "$((16 / NNODES))" --node-rank "$NODE_RANK" --master-addr "$HEAD_ADDR" --master-port 29500 scripts/nccl_probe.py'
~~~

Expected: PASS from all 16 ranks for all-reduce, all-gather and reduce-scatter.
This tests correctness, not interconnect throughput. For performance tuning
run NCCL tests separately and inspect the actual transport selected in logs.

## 3. Minimal end-to-end launch

On both nodes, with the same environment as above:

~~~bash
export TP=4 MAX_MODEL_LEN=8192 MAX_NUM_SEQS=2 MAX_BATCHED_TOKENS=1024
export GPU_MEMORY_UTILIZATION=0.85
DRY_RUN=1 scripts/container.sh
scripts/container.sh
~~~

Head node serves 127.0.0.1:8000; the second node is headless. The generated
command uses explicit --moe-backend marlin, --attention-backend FLASH_ATTN,
--all2all-backend allgather_reducescatter, default KV cache dtype, eager mode
and the original checkpoint quantization metadata. No speculative decoding,
no quantization overrides and no automatic precision fallback. vLLM flags
and Python frontend support are checked against the actual runtime; if a flag
or backend is rejected, record the error and inspect that exact build.

After /v1/models is ready, on the head node:

~~~bash
python scripts/smoke_api.py --requests 4 --concurrency 1
python scripts/smoke_api.py --requests 16 --concurrency 4 --out reports/api-c4.json
~~~

Smoke script logs transport success, completion token counts, aggregate
throughput, median end-to-end latency and simple arithmetic exact-answer
count. A transport PASS is **not** a numerical parity or performance claim.

For Claude Code via a trusted LiteLLM/OpenAI-compatible proxy, restart with
TOOLS=1 (Ergo reasoning/tool parsers), validate tool-call round trips, then
route the proxy to http://<head-private-ip>:8000/v1 with model ergo. Only
bind API_HOST to a private interface if necessary; set VLLM_API_KEY and
restrict access to the authorized proxy. Do not place keys in the repository.

## 4. Qualification before speed tuning

1. Inspect exact source and actual failing kernel/dispatch path. Use the same
   reference math (per-expert RMSNorm before routing weights, ReLU squared,
   original activation QDQ, FP32 gated residual, correct global NoPE and local RoPE).
2. Run actual upstream Marlin/QDQ unit tests on SM80. Compare the real kernel
   against the upstream reference at multiple expert counts, token batches,
   extreme scale values, and at least two routing patterns. The independent
   scripts/reference.py covers only a small mathematical subset and assumes
   packing; it is not wired into vLLM. Validate packing and QDQ rounding against
   upstream first. Never replace the specialized expert with SwiGLU.
3. Compare full-model greedy generation/logits/logprobs against a trusted
   H200/Blackwell MXFP4 run using identical snapshot, tokenizer, sampling,
   context and prompts. Investigate deviations rather than silently relaxing
   tolerances or substituting MXFP8/BF16. Test parser and tool use separately.
4. Increase context 8K -> 32K -> 128K, then concurrency 2 -> 4 -> 8 -> 16.
   Record peak VRAM, TTFT, TPOT, throughput, errors, and numerical drift.
   Initial smoke code measures only aggregate output rate and E2E latency;
   use vLLM's benchmark suite for TTFT/TPOT and long-context load tests.
5. Compare TP4 x DP4 with TP8 x DP2 at equal workload; only then investigate
   CUDA Graph, chunked prefill tuning, prefix caching or DSpark.

See docs/PORT_STATUS.md and docs/SOURCES.md for known blockers and evidence.

## CPU tests

~~~bash
python -m pip install numpy
python -m unittest discover -s tests -v
for f in scripts/*.sh; do bash -n "$f"; done
python -m compileall -q scripts tests
~~~

The tests do not require GPUs or the model. GPU, vLLM, CUDA build and NCCL
qualification have not been run in the authoring environment.
