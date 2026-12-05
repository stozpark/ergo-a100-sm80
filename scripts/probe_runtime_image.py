#!/usr/bin/env python3
"""Minimal actual image qualification, before expensive model loading."""
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import torch

import patch_sm80_qdq as qdq
import patch_sm80_guard as guard
import patch_sm80_fusion as fusion


def main():
    assert (torch.version.cuda or "").startswith("13."), torch.version.cuda
    assert torch.version.hip is None and torch.cuda.is_available()
    assert torch.cuda.get_device_capability(0)==(8,0)
    assert "A100" in torch.cuda.get_device_name(0)
    assert torch.cuda.get_device_properties(0).total_memory>=75*2**30
    archs=torch.cuda.get_arch_list()
    assert "sm_80" in archs, archs
    with torch.cuda.device(0):
        a=torch.ones((128,128),device="cuda",dtype=torch.bfloat16)
        assert torch.all((a@a)==128).item()
    from vllm import ModelRegistry
    assert "ErgoForCausalLM" in ModelRegistry.get_supported_archs()
    spec=importlib.util.find_spec("vllm")
    root=Path(next(iter(spec.submodule_search_locations)))
    qdq.checked_patch((root/qdq.REL).read_bytes())
    guard.checked_patch((root/guard.REL).read_bytes())
    fusion.checked_patch((root/fusion.REL).read_bytes())
    from vllm import _custom_ops as ops
    from vllm.vllm_flash_attn.flash_attn_interface import is_fa_version_supported
    assert hasattr(ops,"gptq_marlin_repack") and hasattr(ops,"moe_wna16_marlin_gemm")
    assert is_fa_version_supported(2)
    torch.cuda.synchronize()
    print("ERGO_RUNTIME_JSON="+json.dumps({"cuda":torch.version.cuda,"torch":torch.__version__,
        "vllm":metadata.version("vllm"),"triton":metadata.version("triton"),"archs":archs,
        "gpu":torch.cuda.get_device_name(0)}))


if __name__=="__main__":
    main()
