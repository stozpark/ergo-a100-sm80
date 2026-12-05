# Port status

Reviewed merge: d6ee23fd2e8e9994ce05127c154f23822e8c1b50 (vLLM PR #71117).
Branch: sm80-qdq-port, Draft PR #1. Initial GPU qualification candidate.

| Work | Status |
| --- | --- |
| Initial SM80 dispatch, CUDA13 CMake, Marlin/repack, QDQ, norm, FA2 review | Reviewed |
| SM80 E4M3 rounding source patch | Implemented; CPU reference tested, GPU compilation pending |
| Opt-in actual Marlin and QAT activation guard | Implemented; CPU patch tests, GPU load pending |
| Synthetic production-shape kernel suite | Implemented; GPU execution pending |
| Automatic official digest/ID selection and CUDA13 runtime checks | Implemented; actual registry/image check pending |
| Automatic SM80 CUDA13.2.1 source-build/export/import fallback | Implemented; unused DeepEP extension dependency removed from derived Dockerfile; shared directory required for multi-node; build pending |
| Bitwise E4M3, cached capability, adaptive tiles and BF16-preserving fusion | Implemented; CPU parity tests, GPU compilation pending |
| Exactness/timing-gated automatic profile selection and rank consensus | Implemented; actual GPU timing pending |
| Model configuration, header checks, full/hash options | Implemented; CPU fixtures tested, real checkpoint pending |
| 16-rank NCCL, checkpoint + launch fingerprint agreement | Implemented; hardware pending |
| One-session orchestration, API tool roundtrip and streaming metrics | Implemented; CPU tests, runtime pending |
| Full-model reference parity | Pending supported reference and SM80 hardware |
| TP4/TP8 and long-context performance | Pending baseline qualification |
| DSpark | Public draft config and generic implementation inspected; disabled for baseline; hardware validation pending |

CPU CI evidence: [run 47541227829](https://github.com/stozpark/ergo-a100-sm80/actions/runs/47541227829)
passed after the rounding-offset correction and autotuning integration.
See Actions for the current branch head. The earlier two finite-domain
rounding regression failures were corrected (half-minus-one is 0x7ffff,
not 0xfffff). No GPU, CUDA build or full-model run has been performed in
the authoring environment.

The current source inspection found a concrete potential incompatibility in
the native E4M3 cast, not proof that every remaining CUDA path is supported.
No speculative broad capability bypass, alternative quantization or silent
math changes. Unknown source blobs fail closed. See QUALIFICATION.md.

The CPU CI now also checks all three source patches and the derived Dockerfile against exact upstream Git blobs rather than relying only on synthetic fixtures. This still does not compile the CUDA/Triton kernels or build the image.
