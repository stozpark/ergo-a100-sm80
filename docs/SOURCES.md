# Public sources reviewed on 2026-12-04

- vLLM / Amazon FMR day-0 integration: https://vllm.ai/blog/2026-12-01-amazon-ergo
  (H200 Marlin W4A16 + Triton MXFP8 activation QDQ, architecture, checkpoint sizes)
- Official deployment recipes: https://recipes.vllm.ai/Amazon-FMR/Ergo
  (dedicated image, H200 TP4 DP2 EP8, original MXFP4 checkpoint)
- Model configuration: https://huggingface.co/Amazon-FMR/Ergo/blob/main/config.json
- vLLM generic quantization support: https://docs.vllm.ai/en/latest/features/quantization/
  (general Marlin MXFP4 on Ampere, not Ergo-specific validation)
- Expert-parallel deployment: https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/
  (multi-node DP rank placement and allgather_reducescatter)
- vLLM CUDA installation/build: https://docs.vllm.ai/en/latest/getting_started/installation/gpu/
- NVIDIA CUDA compatibility: https://docs.nvidia.com/deploy/cuda-compatibility/

Source-level limitations: the public vllm/model_executor/models/ergo.py
path returned 404 during inspection. No exact vLLM commit SHA, Docker image
digest or full Hugging Face model revision was verified in this environment.
The scripts therefore require real runtime artifact IDs rather than inventing them.


## Final source review

- Merged Ergo support: https://github.com/vllm-project/vllm/commit/d6ee23fd2e8e9994ce05127c154f23822e8c1b50
- Exact config: https://huggingface.co/Amazon-FMR/Ergo/blob/main/config.json (8192 hidden, 4096 routed intermediate, 8192 shared intermediate, 32768 first dense, 63 MoE layers).
- Ergo tokenizer: https://huggingface.co/docs/transformers/model_doc/ergo (supports conversion from SentencePiece when tokenizer.json is absent).
- Draft config: https://huggingface.co/Amazon-FMR/Ergo-dspark/blob/main/config.json (Qwen3, 5 layers, BF16, block 8, target layer IDs 1/16/31/46/61, SWA 32768).
- Generic DSpark implementation at reviewed merge: vllm/model_executor/models/qwen3_dspark.py and vllm/v1/worker/gpu/spec_decode/dspark/speculator.py.
- Official H200 recipe is not an A100 performance guarantee. No actual CUDA13 image digest, checkpoint payload, SM80 kernel execution or end-to-end run has been inspected on hardware.
