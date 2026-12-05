#!/usr/bin/env python3
"""Source-locked, opt-in post-load guard; does not replace numerical kernels."""
import argparse
import importlib.util
import os
from pathlib import Path
import tempfile
from patch_sm80_qdq import blob_sha

UPSTREAM_BLOB = "d0f824aab6b8e85bffb883499811e1f90bf32836"
REL = "models/ergo/nvidia/moe.py"
OLD = "        experts.post_gemm2_hook = self._finalize_routes\n"
NEW = "        # This opt-in guard is for the original MXFP4 Ergo on SM80.\n        # The generic oracle can report BF16 even when Marlin emulates QAT.\n        if __import__(\"os\").environ.get(\"ERGO_SM80_REQUIRE_MARLIN\") == \"1\":\n            device = self.experts.routed_experts.expert_output_norm_scale.device\n            if device.type != \"cuda\" or torch.cuda.get_device_capability(device) != (8, 0):\n                raise RuntimeError(\"Ergo SM80 guard requires a CUDA SM80 device\")\n            if not isinstance(experts, MarlinExperts):\n                raise RuntimeError(f\"Ergo SM80 guard: expected MarlinExperts, got {type(experts).__name__}\")\n            if not experts.emulate_mxfp8_activations:\n                raise RuntimeError(\"Ergo SM80 guard: MXFP8 activation QDQ is disabled\")\n            if self.experts.routed_experts.moe_config.qat_activation_key != kMxfp8Dynamic:\n                raise RuntimeError(\"Ergo SM80 guard: incorrect QAT activation key\")\n            print(\"ERGO_SM80_MARLIN_QDQ_GUARD_PASS\", flush=True)\n        experts.post_gemm2_hook = self._finalize_routes\n"


def checked_patch(raw):
    s = raw.decode()
    if blob_sha(raw) == UPSTREAM_BLOB and s.count(OLD) == 1:
        changed = s.replace(OLD, NEW, 1).encode()
        compile(changed, REL, "exec")
        return changed, False
    if s.count(NEW) == 1:
        original = s.replace(NEW, OLD, 1).encode()
        if blob_sha(original) == UPSTREAM_BLOB:
            return raw, True
    raise ValueError(f"Unreviewed Ergo MoE source: {blob_sha(raw)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    if a.source is None:
        spec = importlib.util.find_spec("vllm")
        if not spec or not spec.submodule_search_locations:
            p.error("vLLM not installed")
        a.source = Path(next(iter(spec.submodule_search_locations))) / REL
    path = a.source.resolve(strict=True)
    raw = path.read_bytes()
    updated, already = checked_patch(raw)
    if a.apply and not already:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(updated)
        try:
            tmp.chmod(path.stat().st_mode & 0o777)
            if path.read_bytes() != raw:
                raise RuntimeError("Source changed during patch")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"{path}: {'already patched' if already else 'applied' if a.apply else 'dry-run'}; blob={blob_sha(updated)}")


if __name__ == "__main__":
    main()
