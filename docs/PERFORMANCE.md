# Performance plan after initial correctness

Baseline TP4 x DP4 x EP16 uses original MXFP4, MXFP8 activation QDQ,
Marlin W4A16, FA2 BF16 KV, eager execution and NCCL allgather/reducescatter.
Official H200 and Blackwell results are not estimates of A100 performance.

## Implemented SM80 optimizations (pre-GPU)

- Normal E4M3 values: round FP32 bit patterns to three retained mantissa
  bits with nearest-even carry. Subnormals use RN rounding at 2**-9 spacing.
  The reference implementation remains available. CPU regression checks
  all finite level/midpoint neighbors and 650,002 dense/random values.
- Cache the device capability result per CUDA device; avoid repeated
  capability queries in the QDQ hot path.
- Adaptive tiling: (1,256) for <=4 rows, (4,512) otherwise, to reduce
  masked rows and improve grid parallelism at small decode batches.
- ReLU2 + QDQ fusion: compute squared ReLU in FP32, explicitly cast to
  input BF16 then convert back to FP32 before the original block scaling.
  This preserves the upstream intermediate rounding and removes one
  kernel launch and one BF16 intermediate write/read on qualifying paths.
- Automatic selection: test reference, fast, adaptive, fusion, fused on
  six production-relevant shapes and both input/activation paths. Require
  bit-exact BF16 including signed zero, in-place QDQ parity, >=5% median
  local microbenchmark gain and no individual case >5% slower. Take the
  minimum score across tested GPUs/nodes via NCCL and choose the highest
  common score. Recheck the selected profile in real synthetic Marlin
  GEMMs before the model load. If no candidate passes, retain reference.
  A poisoned CUDA context or mandatory probe failure stops the run.

These are candidate kernel improvements, not measured A100 end-to-end
speedups. The default test samples one GPU per node; ALL_LOCAL_GPUS=1
tests every GPU. Files: scripts/tune_sm80.py, patch_sm80_qdq.py,
patch_sm80_fusion.py, qualify.py, nccl_probe.py. Results:
tune-gpu*.json, optimization.json, optimized-gpu*.json.

## Controlled comparisons

Use fresh QUALIFY_ID for each experiment, same checkpoint, code and
runtime, and fixed benchmark prompts, temperature, generation limit and
request counts. Change one factor at a time.

| Candidate | Control | Measure |
| --- | --- | --- |
| TP4 vs TP8 | TP=4 or TP=8, context 8192 | aggregate tok/s, TTFT, estimated TPOT, peak memory |
| Batch budget | MAX_BATCHED_TOKENS=1024 then 2048/4096 | prefill vs decode latency, OOM |
| Sequence count | MAX_NUM_SEQS=2 then 4/8 | concurrency scaling, queueing |
| Context | MAX_MODEL_LEN=8192 then 32768/131072 | prefill latency, KV capacity, retrieval accuracy |
| Transport | real IB/RoCE vs TCP if both available | NCCL bandwidth and end-to-end latency |

Initial weight estimate at TP4 is 46.19 GiB/GPU, at TP8 39.84 GiB/GPU.
For 1M tokens, global BF16 KV alone is 16/8 GiB per sequence per GPU,
respectively. Windowed KV, communication, repacking, activation, hybrid
page allocation and graph buffers are extra. The estimate is not an
observed peak. Use scripts/memory_plan.py for scenario planning.

The baseline runner's stream benchmark does not synthesize long-context
prompts; changing MAX_MODEL_LEN tests the allocation/startup, not long
context quality or prefill performance. Use a tokenizer-verified fixed
prompt-length suite and vLLM benchmark tools for these metrics. Obtain
trusted H200 MXFP4 logits/logprobs under identical model revision,
tokenizer and prompts; compare before claiming full-model parity.

## CUDA graphs and DSpark

Do not enable graph capture until the patched QDQ branch, dispatch and
device query behavior are validated under capture. Do not change the
precision to make a speed test pass.

Official draft: Amazon-FMR/Ergo-dspark (BF16 Qwen3, 5 layers, block 8,
target layers 1/16/31/46/61, sliding window 32768). At the reviewed vLLM
merge, generic qwen3_dspark.py and the GPU DSpark speculator implement
the Markov and confidence heads. The official Ergo recipe enables DSpark
with a separate draft KV pool and probabilistic draft/block rejection.
No SM80-specific incompatibility is established by this limited static
review, but noncausal FA2, draft weight mapping, target hidden states,
sampling/rejection correctness, extra KV allocation and CUDA graphs are
not tested. Do not claim a DSpark speedup for A100.

After baseline passes, use a separate pinned draft checkpoint, add the
following options to a reviewed copy of the generated serving command,
and run a distinct qualification under an appropriate memory budget:

~~~text
--draft-kv-pool
--speculative-config '{"method":"dspark","model":"/path/to/pinned/ergo-dspark","num_speculative_tokens":8,"attention_backend":"FLASH_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block"}'
~~~

This is an experimental follow-up configuration from the official recipe,
not an automatically validated SM80 launch. Compare greedy outputs against
baseline; for stochastic generation use distribution/acceptance checks.
Measure accepted tokens per draft, TTFT, TPOT, aggregate throughput and
peak VRAM. Retain baseline if correctness fails or speed regresses.
The qualification runner deliberately leaves DSpark disabled.
