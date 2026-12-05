# One-session initial qualification

## Status and prerequisites

The GPU run has deliberately not been performed. The source review and CPU
tests do not establish actual CUDA compilation, kernel parity or model quality.
Use a dedicated reservation of 16 A100 80GB SM80 GPUs, either two nodes of
8 or one node of 16, with a working private network and compatible NVIDIA
driver. CUDA 13 requires the R580 family or newer; the exact toolkit minor
and PTX requirements may require a newer driver. Check the actual runtime,
not merely nvidia-smi's displayed CUDA version.

### 1. Prepare the runtime

Inspect the official release image first. It may not be CUDA 13 or contain
the exact source blobs; do not downgrade CUDA or disable the checks.

~~~bash
docker pull vllm/vllm-openai:amazon-fmr-ergo
docker image inspect vllm/vllm-openai:amazon-fmr-ergo --format '{{index .RepoDigests 0}}'
export IMAGE='vllm/vllm-openai@sha256:<recorded-digest>'
docker run --rm --gpus all --entrypoint python "$IMAGE" -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.get_arch_list()); assert (torch.version.cuda or "").startswith("13.")'
~~~

If the image fails, use the reviewed source build instead. In a disposable
CUDA13 development environment with nvcc 13.x and a CUDA13 PyTorch 2.14.0
wheel (the upstream pinned build requirement), use the exact merge:

~~~bash
git clone https://github.com/vllm-project/vllm.git /path/to/disposable-vllm
git -C /path/to/disposable-vllm checkout d6ee23fd2e8e9994ce05127c154f23822e8c1b50
export VLLM_SRC=/path/to/disposable-vllm
# Activate a dedicated venv with compatible torch, triton and uv installed.
scripts/build_sm80.sh
~~~

The helper requires the pinned commit, CUDA13 toolkit/runtime and torch version;
it locks installed Torch/Triton packages during the build and sets
TORCH_CUDA_ARCH_LIST=8.0. The build is untested; do not claim a reproducible
container image exists until the actual build succeeds. For native
execution use the same environment on both nodes. Use a disposable
checkout/venv because the exact source files are modified by the runner.

### 2. Prepare the checkpoint

Review Amazon's model license, confirm available storage (model payload
roughly 626 GB plus substantial cache/filesystem headroom), and pin the HF
revision. Download on a network-enabled machine if the cluster is isolated.

~~~bash
python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("Amazon-FMR/Ergo").sha)'
export MODEL_REV='<actual-full-revision>'
hf download Amazon-FMR/Ergo --revision "$MODEL_REV" --local-dir /path/to/pinned/ergo-mxfp4
~~~

Use the same revision/snapshot on every node. The runner never downloads
weights, never overrides the checkpoint quantization, and disables HF
online resolution during tests. Header fingerprint does not prove payload
integrity; FULL_HASH=1 reads the entire checkpoint and compares the full
fingerprint across nodes. For authenticity verify publisher checksums if
available. Host RAM, storage bandwidth and exact layout are not assumed.

### 3. Run on each allocated node

Clone the PR branch and pin the same code commit on both nodes.

~~~bash
git clone -b sm80-qdq-port https://github.com/stozpark/ergo-a100-sm80.git
cd ergo-a100-sm80
export IMAGE='vllm/vllm-openai@sha256:<actual-CUDA13-image-digest>'
export HOST_MODEL_DIR=/path/to/pinned/ergo-mxfp4
export HEAD_ADDR=<private-head-IP>
export NNODES=2 NODE_RANK=0
export QUALIFY_ID=ergo-a100-run01
export TP=4 MAX_MODEL_LEN=8192 MAX_NUM_SEQS=2
export GPU_MEMORY_UTILIZATION=0.85
scripts/container.sh scripts/qualify.sh
~~~

Change NODE_RANK to 1 on the other node; start both in the same reservation.
For one 16-GPU node use NNODES=1 and NODE_RANK=0. For native execution,
activate the reviewed venv, set MODEL_DIR to the local checkpoint and run
scripts/qualify.sh (without Docker). Set NET_IFACE to the real private
network interface if necessary; ENABLE_RDMA=1 explicitly exposes IB devices
in Docker only when available. Permit the private cluster traffic needed by
NCCL and DP RPC. API is bound to loopback during qualification, never public.
Use a fresh QUALIFY_ID for every attempt; existing logs are not overwritten.

Optional controls:
- ALL_LOCAL_GPUS=1: repeat the synthetic suite on every GPU rather than one
  per node. All GPUs still get basic BF16 smoke and NCCL tests.
- KERNEL_ONLY=1: weight-free checks only; no checkpoint mount or inference.
- PRODUCTION_SHAPES=0: small synthetic GEMM only (weaker qualification).
- FULL_HASH=1: full checkpoint hashing rather than header fingerprint.
- SESSION_TIMEOUT=14400, STARTUP_TIMEOUT=7200: per-node session/startup
  deadlines in seconds, adjustable for storage/network speed.
- BENCH_CONCURRENCIES=1,4,8,16 and BENCH_REQUESTS=16: API benchmark
  (request count must be at least maximum concurrency).
- NCCL_PORT=29500, DP_RPC_PORT=13345, API_PORT=8000: choose unused ports.

## Gates and evidence

| Order | Gate | Output |
| --- | --- | --- |
| 1 | CUDA13, A100 80GB, SM80, BF16 GEMM, registry and CLI | runtime.json, runtime.log |
| 2 | Source audit, exact QDQ and guard patch blobs | source-audit.json, check/apply logs |
| 3 | QDQ rounding, repacking/GEMM, ReLU2, route norm, residual, FA2 and paged BF16 KV | qdq_gpu*.log, kernels-gpu*.json |
| 4 | Config, all shard headers, tensor/index names, offsets, sizes, tokenizer and available memory | preflight.json |
| 5 | NCCL 16-rank collectives, checkpoint and run fingerprint agreement | nccl.log, run-config.json |
| 6 | Guarded model load and API readiness | serve.log, server-console.log |
| 7 | Exact arithmetic, model-emitted tool call and synthetic tool return, streaming throughput | api.json |
| 8 | Terminate head server group; check peer shutdown | status.json |

Reports live under reports/<QUALIFY_ID>/nodeN. The head must report
PASS_INITIAL_QUALIFICATION before treating the run as an initial success.
PASS_KERNEL_ONLY is not full-model success. PEER_SERVING is not a pass;
headless worker may need Ctrl-C after the head exits. Check both nodes'
logs; the head only sees local guard output. Failure exits nonzero and
preserves partial records, without automatic retry or relaxed tolerances.
If a peer fails before rendezvous, the other node may wait until its
configured deadline or operator cancellation. No SSH or remote shutdown
is attempted by the runner.

The kernel probes compare independently unpacked weights, CPU E4M3
rounding, and FP32 reference math; tolerances are provisional diagnostic
thresholds, not evidence of full-model parity. Streaming TTFT counts the
first visible reasoning or answer delta; estimated TPOT is derived from
stream timestamps and output usage, not actual per-token CUDA timings.
A smoke/API pass is not a claim of original model accuracy, 1M context,
Claude Code compatibility, production throughput, or DSpark readiness.

Before sharing reports, redact cluster addresses and any sensitive
environment information. Do not upload raw model weights or access keys.
