# SM80 QDQ candidate — not GPU qualified

Upstream merged PR: https://github.com/vllm-project/vllm/pull/71117

Reviewed head: 76c42cfb66e2741f0dae3f751336b0b6847eaaed.
Model source is vllm/models/ergo/nvidia/, not the old models/ergo.py.
MarlinExpertsBase accepts CUDA capability >= 7.5, MXFP4Config requires >= 8.0.
Ergo requires MXFP8 activation QDQ before both GEMMs, ReLU squared, and
per-route normalization before the weighted sum. Do not skip those operations.
The upstream QDQ uses tl.float8e4nv, a potential SM80 compilation blocker
with standard Triton (verify the installed compiler).

Reviewed source:
https://github.com/vllm-project/vllm/blob/76c42cfb66e2741f0dae3f751336b0b6847eaaed/vllm/model_executor/layers/quantization/utils/mxfp8_utils.py#L172-L177
Git blob: 8598b647b72efff807959dd2627f0b65bfa6ed39 (also seen on main).

Candidate: retain existing block scale and replace the E4M3 cast only
on SM80 with FP32/integer nearest-even rounding. Finite normalized inputs
are expected to be bounded by 448 by block scaling. Extreme scales,
nonfinite behavior, actual Triton compilation and performance remain
unverified. No Hopper/Blackwell behavior is changed.

Run the weight-free GPU gate on a disposable CUDA 13 container before
downloading weights. IMAGE must be the inspected immutable image digest.

~~~bash
docker run --rm --gpus all --ipc=host -v "$PWD:/work:ro" -w /work \
  --entrypoint /bin/bash "$IMAGE" -lc '
    python scripts/patch_sm80_qdq.py &&
    python scripts/patch_sm80_qdq.py --apply &&
    python scripts/probe_sm80_qdq.py
  '
~~~

Unknown source blobs are rejected rather than automatically patched.
If the probe fails, retain logs and stop. For server launch, apply and
probe within the same disposable container on each node:

~~~bash
scripts/container.sh -c 'python scripts/patch_sm80_qdq.py --apply && python scripts/probe_sm80_qdq.py && exec scripts/serve.sh'
~~~

CPU tests exercise a mathematical mirror and patch anchors, not the actual
Triton kernel. This branch is not a completed SM80 port. Further gates:
checkpoint layout/loading, Marlin repacking/GEMM, route normalization,
attention, 16-rank communication and full-model parity. PP is not advertised
by the reviewed model class, so keep TP4/DP4/EP16 as the first trial.


## Integrated validation

The recommended path is now [QUALIFICATION.md](QUALIFICATION.md). It applies both the QDQ patch and the actual post-load Marlin/QAT guard in the same disposable runtime, checks the original checkpoint and runs the 16-rank test. The earlier commands are focused single-component diagnostics only.


## Optional optimization profiles

The current patch preserves the arithmetic reference and adds a selectable
normal-bit rounding path, adaptive tile and SM80 ReLU2+QDQ fusion.
All are disabled in the compatibility reference. scripts/tune_sm80.py
compares candidate outputs bit-for-bit and measures CUDA-event latency;
16-rank consensus chooses the best common passing candidate, or reference.
The source-lock covers Marlin activation as well as QDQ and the Ergo guard.
See PERFORMANCE.md for the exact selection criteria and limitations.
