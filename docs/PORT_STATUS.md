# Port status (2026-12-04)

| Gate | Status |
| --- | --- |
| Public model configuration and official H200 path | Reviewed in initial research |
| 16-GPU topology and command construction | CPU tested locally |
| MXFP4 unpacking and independent ReLU2/RMSNorm reference | CPU tested on synthetic fixtures |
| CUDA 13 build helper | Shell syntax checked locally; not built |
| Installed Ergo source inventory | CPU fixture tested; actual source not inspected |
| CUDA 13 runtime + SM80 BF16 probe | Implemented, GPU run pending |
| NCCL 16-rank correctness | Implemented, GPU run pending |
| Ergo-specific SM80 Marlin and MXFP8 activation QDQ | Unknown; requires source and hardware |
| Checkpoint load and OpenAI endpoint | Unknown; requires 16 GPUs |
| Numerical parity with supported hardware | Not tested |
| Production throughput / long context / tool use | Not tested |

## Source patch policy

No speculative CUDA patch is supplied in this initial commit. The upstream
Ergo model path could not be retrieved from GitHub's public main branch.
The release image is the first source of truth. Do not change broad CUDA
capability predicates (e.g. pretend SM80 is SM90), remove QDQ, disable expert
normalization, or force a generic gated MoE. These can produce incorrect
results or invalid GPU instructions even if the server appears to start.

If the first launch fails:

- Missing Ergo registration: obtain the official day-0 revision or image;
  check the exact runtime CUDA major before attempting a rebuild.
- No kernel image / unsupported compute capability: inspect source and
  build architectures. Rebuild with CUDA 13 SM80 only when all dependencies
  are compatible. Inspect cubins/PTX with cuobjdump if installed.
- Unsupported expert/backend: inspect the Ergo-specific Marlin dispatch,
  per-expert output normalization, activation QDQ and shape assumptions;
  only introduce a narrowly scoped alternative with actual reference tests.
- OOM: inspect actual resident/peak allocations and sharding; 626 GB
  checkpoint size alone does not establish GPU fit. Start with 8K and eager.
- NCCL hang: verify rendezvous addresses/interfaces, rank mapping, runtime
  versions, interconnect and firewall. Do not assume IB is available.

Return the actual source-audit report, preflight JSON and server failure log
(redact credentials and internal hostnames/IPs before sharing). Where
possible provide the exact source files selected by the report and the
immutable image/source revisions. These are needed for a real source patch.
