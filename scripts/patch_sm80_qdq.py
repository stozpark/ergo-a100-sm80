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
     "        DEQUANT: tl.constexpr,\n        ERGO_SM80_EMULATE_E4M3: tl.constexpr = False,\n"),
    ("            xq = xq.to(tl.float8e4nv).to(tl.float32) * descale[:, :, None]\n",
     "            if ERGO_SM80_EMULATE_E4M3:\n                # E4M3FN nearest-even rounding in fp32, for finite scaled inputs.\n                bits = xq.to(tl.uint32, bitcast=True)\n                mag = (bits & 0x7fffffff).to(tl.float32, bitcast=True)\n                exp = ((bits >> 23) & 255).to(tl.int32)\n                # Normal spacing 2**(e-3), subnormal spacing 2**-9.\n                sbias = tl.maximum(exp - 3, 118)\n                step = (sbias << 23).to(tl.float32, bitcast=True)\n                inv = ((254 - sbias) << 23).to(tl.float32, bitcast=True)\n                units = mag * inv\n                lo = tl.floor(units)\n                frac = units - lo\n                up = (frac > 0.5) | ((frac == 0.5) & ((lo.to(tl.int32) & 1) != 0))\n                rounded = tl.minimum((lo + up.to(tl.float32)) * step, 448.0)\n                signed = rounded.to(tl.uint32, bitcast=True) | (bits & 0x80000000)\n                xq = tl.where(exp == 255, xq, signed.to(tl.float32, bitcast=True))\n            else:\n                xq = xq.to(tl.float8e4nv).to(tl.float32)\n            xq = xq * descale[:, :, None]\n"),
    ("        DEQUANT=True,\n        num_warps=2,\n",
     "        DEQUANT=True,\n        ERGO_SM80_EMULATE_E4M3=(\n            x.device.type == \"cuda\" and torch.version.hip is None\n            and torch.cuda.get_device_capability(x.device) == (8, 0)\n        ),\n        num_warps=2,\n"),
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
