# Source audit: merged Ergo support, CUDA 13 / SM80

Pinned upstream merge commit [d6ee23f](https://github.com/vllm-project/vllm/commit/d6ee23fd2e8e9994ce05127c154f23822e8c1b50), PR [#71117](https://github.com/vllm-project/vllm/pull/71117). The QDQ and Ergo MoE blobs were verified unchanged at this merge. Source findings are not hardware validation.

| Path at pinned merge | Finding / action |
| --- | --- |
| CMakeLists.txt, csrc/quantization/marlin/generate_kernels.py | CUDA >=13 lists SM80; generated BF16 x E2M1 x E8M0 group32 Marlin instantiations; SM80 MoE/repack build path exists. No C++ capability bypass. |
| vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py | Repack uses each actual tensor dimension, handles non-gated ReLU2 (N not 2N), preallocates expert output, permutes E8M0 scales. Synthetic full geometry and scales need GPU validation. |
| vllm/model_executor/layers/fused_moe/experts/marlin_moe.py | Device predicate >=7.5; MXFP4 config min SM80; explicit Marlin, non-gated activation, post-GEMM2 hook. QDQ before GEMM1 and after ReLU2. |
| vllm/model_executor/layers/fused_moe/oracle/mxfp4.py | Strict quant scheme currently classifies Marlin as BF16 even with model QAT emulation; setting VLLM_STRICT_QUANT_SCHEME=1 can block the intended backend. Leave it off and require actual Marlin+QAT guard. Do not override quantization_config activation. |
| vllm/models/ergo/nvidia/moe.py | Router FP32 output, sigmoid+bias, per-expert norm before weighted sum; requires EP for TP-sharded experts with DP>1. Guard is opt-in, bound to exact blob d0f824aab6b8e85bffb883499811e1f90bf32836; rejects absent QDQ. |
| vllm/model_executor/layers/fused_moe/router/gate_linear.py | SM80 BF16 input with FP32 output takes cuBLAS torch.mm out_dtype path; no new native FP8 router required. |
| vllm/model_executor/layers/fused_moe/post_expert_norm.py | Per-route normalization, remote expert/invalid index masking and BF16 rounding before weighted accumulation; Triton FP32 math. |
| vllm/models/ergo/nvidia/ops/norm.py | FP32 gated residual, BF16 shared norm and next projection; general Triton operations, 8192 row. |
| vllm/models/ergo/nvidia/attention.py | Q/K RMSNorm, interleaved RoPE only local layers, global NoPE. |
| vllm/v1/attention/backends/flash_attn.py, fa_utils.py | SM80 and head_dim128 accepted; FA2 on SM80, BF16 KV, local left window=511 excluding current token. Probe prefill and paged decode. |
| vllm/models/ergo/nvidia/model.py | All layers instantiated; does not advertise SupportsPP. Do not assume PP2 or elastic EP. |

## Probes before loading full weights

Run on disposable CUDA13 image after QDQ patch:

~~~bash
python scripts/patch_sm80_guard.py --apply
python scripts/probe_sm80_qdq.py
python scripts/probe_ergo_kernels.py --production-shapes
~~~

The new kernel probe exercises real upstream repack, MoE Marlin GEMMs with QDQ+ReLU2, routewise norm (including remote experts), gated residual, fused QK norm/RoPE, FA2 full/local attention and paged BF16 cache insertion/decode. Uses fixed random seed, independent nibble decode and CPU E4M3 rounding plus FP32 torch references. The tolerances are predeclared diagnostic thresholds; a pass is not a claim of exact end-to-end checkpoint parity. Report numeric errors. No GPU runs were performed by the author.

Initial execution remains eager, BF16 KV, no DSpark, no CUDA graphs, no fused prefill or FP8 KV, no expert rebalancing. Source changes are restricted to opt-in QDQ and post-load guard; do not blindly relax CUDA checks.
