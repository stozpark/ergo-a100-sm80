# Amazon Ergo on A100 SM80 / CUDA 13

**Pre-GPU qualification candidate — not a validated A100 port.**

Target: original Amazon-FMR/Ergo MXFP4, 16 x A100 80GB, CUDA 13.x.
Default topology: two 8-GPU nodes, TP4 x DP4 x EP16. One 16-GPU
node also supported by the launcher. CUDA 12.x is intentionally excluded.

## Start here

- [One-session qualification runbook](docs/QUALIFICATION.md)
- [Port status and open gates](docs/PORT_STATUS.md)
- [Exact upstream source audit](docs/SOURCE_AUDIT.md)
- [SM80 QDQ candidate patch](docs/SM80_QDQ.md)
- [Post-baseline performance plan](docs/PERFORMANCE.md)

Reviewed upstream: [vLLM merge d6ee23f](https://github.com/vllm-project/vllm/commit/d6ee23fd2e8e9994ce05127c154f23822e8c1b50).
The SM80-only QDQ patch replaces the unsupported standard Triton E4M3 cast
with explicit nearest-even rounding. A second source-locked patch checks
the actual Marlin+MXFP8 activation path when experts are loaded. Both fail
closed on an unknown source blob. No native FP8/FP4 capability spoofing,
silent activation fallback, model re-quantization or global capability bypass.

## Quick run (automatic CUDA 13 image preparation)

On each reserved node use the same checkpoint revision, code and QUALIFY_ID.
Change NODE_RANK to 1 on the second node. No manual IMAGE digest is required.

~~~bash
export HOST_MODEL_DIR=/path/to/pinned/ergo-mxfp4
export HEAD_ADDR=<private-head-IP>
export NNODES=2 NODE_RANK=0 QUALIFY_ID=ergo-a100-01
# Shared writable directory: required for automatic multi-node source-build fallback.
export ERGO_RUNTIME_DIR=/shared/path/ergo-runtime
export ERGO_SHARED_RUNTIME=1
scripts/run.sh
~~~

The launcher pulls the official image, records its immutable registry digest
and local ID, checks CUDA 13/SM80 plus the exact source blobs, and reuses the
runtime lock. If the official image fails, it attempts the reviewed upstream
CUDA 13.2.1 Docker build (SM80 only, without unused DeepEP extensions), exports a SHA256-checked image archive,
and loads that exact archive on peers sharing the runtime directory.
A shared filesystem is not assumed; without it multi-node build fallback
stops rather than building independent images. Network access, disk space,
compatible NVIDIA driver, Docker and git are required. The actual image
and build have not been tested on the target machines.

Set NET_IFACE and ENABLE_RDMA only for your actual network configuration.
A native CUDA13 venv/source checkout can use scripts/qualify.sh directly;
set MODEL_DIR instead of HOST_MODEL_DIR. See the runbook for preparation,
timeouts, cleanup, log files and safety gates. The image tag alone does not
prove the image uses CUDA 13 or includes SM80 support.

The runner checks runtime, source/patches, kernel math, QDQ autotuning, checkpoint headers,
NCCL correctness and fingerprints, server initialization, exact-answer
and tool-call behavior, and streaming concurrency 1/4/8/16. It retains
failed-stage logs and does not treat GPU availability as successful inference.
Headless peer may need Ctrl-C when the head finishes. The tuner selects among reference, fast rounding, adaptive tiles, standalone fusion and combined fusion using exact tested outputs and CUDA-event timing. All ranks use the same best common score; a candidate that fails correctness or timing retains the reference. Actual throughput remains unmeasured.

## Memory planning

~~~bash
python scripts/memory_plan.py --tp 4 --context 8192 --seqs 2
python scripts/memory_plan.py --tp 8 --context 131072 --seqs 4
~~~

Approximate nominal weights per GPU: TP4/DP4 46.19 GiB; TP8/DP2 39.84 GiB.
This accounts for expert sharding and dense replication across DP groups.
Actual allocation, repacking peak, caches and communication buffers must
be measured. Initial baseline uses eager execution, FA2, BF16 KV,
allgather/reducescatter, context 8192, two sequences per DP rank.

## CPU tests

~~~bash
python -m pip install numpy
python -m unittest discover -s tests -v
for f in scripts/*.sh; do bash -n "$f"; done
python -m compileall -q scripts tests
~~~

No model weights or credentials are stored in this repository.
