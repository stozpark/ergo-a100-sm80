# One-session initial qualification

## Status and prerequisites

The GPU run has deliberately not been performed. The source review and CPU
tests do not establish actual CUDA compilation, kernel parity or model quality.
Use a dedicated reservation of 16 A100 80GB SM80 GPUs, either two nodes of
8 or one node of 16, with a working private network and compatible NVIDIA
driver. CUDA 13 requires the R580 family or newer; the exact toolkit minor
and PTX requirements may require a newer driver. Check the actual runtime,
not merely nvidia-smi's displayed CUDA version.

### 1. Automatic runtime preparation

scripts/run.sh invokes scripts/container.sh, which calls prepare_runtime.py
when IMAGE is unset. It performs the following host-side actions:

1. Check Docker and NVIDIA driver branch (R580 minimum).
2. Pull vllm/vllm-openai:amazon-fmr-ergo, record registry digest and
   immutable local image ID; inspect the actual image with a GPU probe.
3. Require CUDA 13.x, A100 80GB SM80, BF16 GEMM, SM80 in the Torch
   arch list, Ergo registration, exact reviewed QDQ/guard/Marlin blobs,
   Marlin operator wrappers and FA2 availability. Full operator tests follow.
4. If qualification fails, attempt a pinned vLLM source build at
   d6ee23fd2e8e9994ce05127c154f23822e8c1b50. The upstream Dockerfile uses
   CUDA 13.2.1; build with torch_cuda_arch_list=8.0, explicitly disable
   precompiled vLLM kernels, and lock both base image digests. Derive a
   source-locked Dockerfile without the unused SM90a/SM100a DeepEP wheel
   build/install dependencies. Retain the upstream Marlin/FA2 build and
   NCCL allgather/reducescatter backend.
5. Probe the result; export the built image once to sm80-runtime.tar,
   hash it, and save runtime-lock.json. The other node loads this exact
   archive, or pulls the exact registry digest. Reuse the existing lock;
   unknown or incompatible images are rejected rather than silently changed.

For two nodes, set ERGO_RUNTIME_DIR to a writable shared directory and
ERGO_SHARED_RUNTIME=1 on both nodes. The shared filesystem must implement
Linux advisory file locking; only one preparation/build runs at a time.
Without shared storage, the official image can be checked independently,
but automatic multi-node build fallback deliberately stops. An operator
can copy a trusted runtime-lock.json and built archive to the second node
before starting; no automatic SSH/registry push is attempted. The NCCL
run fingerprint checks the actual image IDs again before serving.

Optional: ERGO_NO_BUILD=1 refuses source-build fallback.
ERGO_BUILD_JOBS=4 and ERGO_NVCC_THREADS=2 bound build parallelism;
ERGO_BUILD_TIMEOUT=28800 is the build timeout in seconds. Use a fresh
runtime directory when changing the reviewed upstream or refreshing
the image. Never delete an in-use lock/archive. An explicit IMAGE can
be a verified registry digest or an existing immutable local image ID.
No host driver installation, sudo or privileged mode is attempted.
The automated fallback is a reviewed but hardware-unverified build recipe,
not a claim that CUDA compilation has succeeded.

If Docker is unavailable, the previous native build helper remains:
checkout the exact reviewed merge in a disposable venv with CUDA13
nvcc and CUDA13 PyTorch 2.14.0, set VLLM_SRC, and run scripts/build_sm80.sh.
Use identical environments on all nodes.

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
export HOST_MODEL_DIR=/path/to/pinned/ergo-mxfp4
export HEAD_ADDR=<private-head-IP>
export NNODES=2 NODE_RANK=0
export QUALIFY_ID=ergo-a100-run01
export ERGO_RUNTIME_DIR=/shared/path/ergo-runtime
export ERGO_SHARED_RUNTIME=1
export TP=4 MAX_MODEL_LEN=8192 MAX_NUM_SEQS=2
export GPU_MEMORY_UTILIZATION=0.85
scripts/run.sh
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
- ALL_LOCAL_GPUS=1: repeat the synthetic suite and autotuning on every GPU
  rather than one representative GPU per node. All GPUs still get basic
  BF16 smoke and NCCL tests.
- ERGO_AUTOTUNE=0 or ERGO_OPT_PROFILE=reference: retain the reference QDQ.
  ERGO_OPT_PROFILE=fast/adaptive/fusion/fused limits candidates; even an
  explicit request must pass the exactness and speed gates.
- KERNEL_ONLY=1 or scripts/run.sh --kernel-only: no checkpoint mount.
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
| 2 | Source audit, exact QDQ, guard and fusion patch blobs | source-audit.json, check/apply logs |
| 3 | QDQ rounding, repacking/GEMM, ReLU2, route norm, residual, FA2, paged BF16 KV, timing candidates | qdq_gpu*.log, kernels-gpu*.json, tune-gpu*.json |
| 4 | Config, all shard headers, tensor/index names, offsets, sizes, tokenizer and available memory | preflight.json |
| 5 | NCCL 16-rank collectives, checkpoint/run fingerprint and common optimization selection | nccl.log, run-config.json, optimization.json |
| 6 | Selected-profile synthetic Marlin regression, guarded model load and API readiness | optimized-gpu*.json, serve.log, server-console.log |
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
