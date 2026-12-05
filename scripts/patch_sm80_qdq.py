#!/usr/bin/env python3
"""Experimental SM80 QDQ source patch; dry-run by default."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import tempfile

UPSTREAM_BLOB = "8598b647b72efff807959dd2627f0b65bfa6ed39"
REL = "model_executor/layers/quantization/utils/mxfp8_utils.py"
REPLACEMENTS = (
    ("        DEQUANT: tl.constexpr,\n",
     "        DEQUANT: tl.constexpr,\n        ERGO_SM80_EMULATE_E4M3: tl.constexpr = False,\n        ERGO_SM80_FAST_ROUND: tl.constexpr = False,\n        ERGO_SM80_RELU2: tl.constexpr = False,\n"),
    ("        x = tl.reshape(x, (BLOCK_M, BLOCK_K // 32, 32))\n",
     "        if ERGO_SM80_RELU2:\n            # Preserve the BF16 boundary of CUDA relu_squared.\n            val = tl.where(x > 0.0, x, 0.0)\n            x = (val * val).to(x_ptr.dtype.element_ty).to(tl.float32)\n        x = tl.reshape(x, (BLOCK_M, BLOCK_K // 32, 32))\n"),
    ("            xq = xq.to(tl.float8e4nv).to(tl.float32) * descale[:, :, None]\n",
     "            if ERGO_SM80_EMULATE_E4M3:\n                bits = xq.to(tl.uint32, bitcast=True)\n                mag_bits = bits & 0x7fffffff\n                mag = mag_bits.to(tl.float32, bitcast=True)\n                exp = ((mag_bits >> 23) & 255).to(tl.int32)\n                if ERGO_SM80_FAST_ROUND:\n                    # E4M3 normals: keep three mantissa bits, ties-to-even.\n                    rounded_bits = (mag_bits + 0xfffff + ((mag_bits >> 20) & 1)) & 0xfff00000\n                    normal = rounded_bits.to(tl.float32, bitcast=True)\n                    # E4M3 subnormal spacing 2**-9. PTX round-nearest-even.\n                    units = tl.minimum(mag, 0.015625) * 512.0\n                    sub = tl.inline_asm_elementwise(\n                        \"cvt.rni.f32.f32 $0, $1;\", constraints=\"=f,f\",\n                        args=[units], dtype=tl.float32, is_pure=True, pack=1\n                    ) * 0.001953125\n                    rounded = tl.where(exp >= 121, normal, sub)\n                else:\n                    sbias = tl.maximum(exp - 3, 118)\n                    step = (sbias << 23).to(tl.float32, bitcast=True)\n                    inv = ((254 - sbias) << 23).to(tl.float32, bitcast=True)\n                    units = mag * inv\n                    lo = tl.floor(units)\n                    frac = units - lo\n                    up = (frac > 0.5) | ((frac == 0.5) & ((lo.to(tl.int32) & 1) != 0))\n                    rounded = (lo + up.to(tl.float32)) * step\n                rounded = tl.minimum(rounded, 448.0)\n                signed = rounded.to(tl.uint32, bitcast=True) | (bits & 0x80000000)\n                xq = tl.where(exp == 255, xq, signed.to(tl.float32, bitcast=True))\n            else:\n                xq = xq.to(tl.float8e4nv).to(tl.float32)\n            xq = xq * descale[:, :, None]\n"),
    ("def mxfp8_e4m3_quant_dequant(\n    x: torch.Tensor, out: torch.Tensor | None = None\n) -> torch.Tensor:\n",
     "@functools.lru_cache(maxsize=32)\ndef _ergo_sm80_capability(device_index: int) -> bool:\n    return torch.version.hip is None and torch.cuda.get_device_capability(device_index) == (8, 0)\n\n\ndef mxfp8_e4m3_quant_dequant(\n    x: torch.Tensor, out: torch.Tensor | None = None, *,\n    ergo_sm80_fast_round: bool | None = None, ergo_sm80_relu2: bool = False,\n    ergo_sm80_tile: tuple[int, int] | None = None,\n) -> torch.Tensor:\n"),
    ("    BLOCK_M, BLOCK_K = 4, 512\n",
     "    import os\n    sm80 = x.device.type == \"cuda\" and _ergo_sm80_capability(x.device.index)\n    if ergo_sm80_fast_round is None:\n        ergo_sm80_fast_round = os.getenv(\"ERGO_QDQ_FAST_ROUND\", \"0\") == \"1\"\n    if ergo_sm80_relu2 and not sm80:\n        raise ValueError(\"Fused Ergo ReLU2 QDQ is SM80-only\")\n    if ergo_sm80_tile is not None and (not sm80 or ergo_sm80_tile not in ((1,256),(1,512),(2,512),(4,512),(4,1024),(8,256))):\n        raise ValueError(\"Unsupported SM80 QDQ tile\")\n    if sm80 and ergo_sm80_tile is None and os.getenv(\"ERGO_QDQ_ADAPTIVE_TILE\", \"0\") == \"1\":\n        ergo_sm80_tile = (1,256) if M <= 4 else (4,512)\n    BLOCK_M, BLOCK_K = ergo_sm80_tile or (4,512)\n"),
    ("        DEQUANT=True,\n        num_warps=2,\n",
     "        DEQUANT=True,\n        ERGO_SM80_EMULATE_E4M3=sm80,\n        ERGO_SM80_FAST_ROUND=sm80 and ergo_sm80_fast_round,\n        ERGO_SM80_RELU2=ergo_sm80_relu2,\n        num_warps=2,\n"),
)

def blob_sha(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def transform(source, reverse=False):
    for old, new in (reversed(REPLACEMENTS) if reverse else REPLACEMENTS):
        if reverse:
            old, new = new, old
        if source.count(old) != 1:
            raise ValueError("Unexpected source anchor")
        source = source.replace(old, new, 1)
    return source


def checked_patch(raw):
    if blob_sha(raw) == UPSTREAM_BLOB:
        updated = transform(raw.decode()).encode()
        compile(updated, REL, "exec")
        return updated, False
    try:
        original = transform(raw.decode(), reverse=True).encode()
        if blob_sha(original) == UPSTREAM_BLOB and transform(original.decode()).encode() == raw:
            return raw, True
    except (ValueError, UnicodeError):
        pass
    raise ValueError(f"Unreviewed source blob {blob_sha(raw)}; expected {UPSTREAM_BLOB}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    if a.source is None:
        spec = importlib.util.find_spec("vllm")
        if not spec or not spec.submodule_search_locations:
            p.error("vLLM not installed; supply --source")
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
                raise RuntimeError("Source changed during patch preparation")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    status = "already patched" if already else "applied" if a.apply else "dry-run"
    print(f"{path}: {status}; blob={blob_sha(updated)}")


if __name__ == "__main__":
    main()
