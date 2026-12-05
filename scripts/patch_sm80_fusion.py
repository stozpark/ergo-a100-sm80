#!/usr/bin/env python3
"""Source-locked, opt-in ReLU2 + QDQ fusion in MarlinExpertsBase."""
import argparse
import importlib.util
import os
from pathlib import Path
import tempfile
from patch_sm80_qdq import blob_sha

UPSTREAM_BLOB = "cb5d8d29819137e4d1d21e8b31c3fef476b98c3c"
REL = "model_executor/layers/fused_moe/experts/marlin_moe.py"
OLD = "        super().activation(activation, output, input, **kwargs)\n        if self.emulate_mxfp8_activations:\n            mxfp8_e4m3_quant_dequant(output, out=output)\n"
NEW = "        # Opt-in SM80 fusion, preserving the BF16 rounding boundary.\n        if (\n            self.emulate_mxfp8_activations\n            and activation == MoEActivation.RELU2_NO_MUL\n            and input.dtype == torch.bfloat16\n            and output.dtype == input.dtype\n            and input.shape == output.shape\n            and input.is_contiguous() and output.is_contiguous()\n            and __import__(\"os\").environ.get(\"ERGO_FUSE_RELU2_QDQ\") == \"1\"\n            and input.device.type == \"cuda\"\n            and torch.version.hip is None\n        ):\n            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import _ergo_sm80_capability\n            if _ergo_sm80_capability(input.device.index):\n                mxfp8_e4m3_quant_dequant(input, out=output, ergo_sm80_relu2=True)\n                return\n        super().activation(activation, output, input, **kwargs)\n        if self.emulate_mxfp8_activations:\n            mxfp8_e4m3_quant_dequant(output, out=output)\n"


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
    raise ValueError(f"Unreviewed Marlin source: {blob_sha(raw)}")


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
