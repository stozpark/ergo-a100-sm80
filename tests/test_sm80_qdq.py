import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import patch_sm80_qdq as qdq


def round_mirror(x):
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    mag = (bits & np.uint32(0x7fffffff)).view(np.float32)
    exp = ((bits >> 23) & 255).astype(np.int32)
    sbias = np.maximum(exp - 3, 118)
    step = (sbias << 23).view(np.float32)
    inv = ((254 - sbias) << 23).view(np.float32)
    units = mag * inv
    lo = np.floor(units)
    frac = units - lo
    up = (frac > .5) | ((frac == .5) & ((lo.astype(np.int32) & 1) != 0))
    rounded = np.minimum((lo + up.astype(np.float32)) * step, np.float32(448))
    return (rounded.view(np.uint32) | (bits & np.uint32(0x80000000))).view(np.float32)


def fast_round_mirror(x):
    x = np.asarray(x,dtype=np.float32)
    bits = x.view(np.uint32)
    mag_bits = bits & np.uint32(0x7fffffff)
    mag = mag_bits.view(np.float32)
    exp = (mag_bits >> 23) & 255
    rounded_bits = (mag_bits + np.uint32(0xfffff) + ((mag_bits >> 20) & 1)) & np.uint32(0xfff00000)
    normal = rounded_bits.view(np.float32)
    sub = np.rint(np.minimum(mag,np.float32(.015625))*np.float32(512))*np.float32(2**-9)
    rounded = np.minimum(np.where(exp>=121,normal,sub),np.float32(448))
    return (rounded.view(np.uint32)|(bits&np.uint32(0x80000000))).view(np.float32)


class QDQTest(unittest.TestCase):
    def test_finite_levels_and_midpoint_neighbors(self):
        levels = np.array([i * 2**-9 for i in range(8)] + [
            (1 + m / 8) * 2.**(e - 7)
            for e in range(1, 16) for m in range(8)
            if (e, m) != (15, 7)], dtype=np.float32)
        mids = (levels[:-1] + levels[1:]) * np.float32(.5)
        ties = np.where(np.arange(len(mids)) % 2 == 0, levels[:-1], levels[1:])
        below = np.nextafter(mids, np.float32(-np.inf))
        above = np.nextafter(mids, np.float32(np.inf))
        x = np.concatenate([levels, mids, below, above])
        want = np.concatenate([levels, ties, levels[:-1], levels[1:]])
        np.testing.assert_array_equal(round_mirror(x), want)
        np.testing.assert_array_equal(round_mirror(-x).view(np.uint32), (-want).view(np.uint32))

    def test_fast_round_dense_domain(self):
        rng=np.random.default_rng(5001)
        x=np.concatenate([
            np.linspace(-448,448,200001,dtype=np.float32),
            np.linspace(-2**-5,2**-5,200001,dtype=np.float32),
            (rng.uniform(-1,1,250000)*np.exp2(rng.integers(-35,9,250000))).astype(np.float32)
        ])
        np.testing.assert_array_equal(fast_round_mirror(x).view(np.uint32),round_mirror(x).view(np.uint32))

    def test_fast_round_boundaries(self):
        levels=np.array([i*2**-9 for i in range(8)]+[
            (1+m/8)*2.**(e-7) for e in range(1,16) for m in range(8) if (e,m)!=(15,7)],dtype=np.float32)
        mids=(levels[:-1]+levels[1:])*np.float32(.5)
        x=np.concatenate([levels,mids,np.nextafter(mids,np.float32(-np.inf)),
                          np.nextafter(mids,np.float32(np.inf))])
        x=np.concatenate([x,-x])
        np.testing.assert_array_equal(fast_round_mirror(x).view(np.uint32),round_mirror(x).view(np.uint32))

    def test_refuses_unknown_blob(self):
        with self.assertRaises(ValueError):
            qdq.checked_patch(b"unreviewed")

    def test_patch_roundtrip_and_idempotence(self):
        fixture = """import functools
import torch

def factory():
    def kernel(
        DEQUANT: tl.constexpr,
    ):
        x = tl.reshape(x, (BLOCK_M, BLOCK_K // 32, 32))
        if True:
            xq = xq.to(tl.float8e4nv).to(tl.float32) * descale[:, :, None]

def mxfp8_e4m3_quant_dequant(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    BLOCK_M, BLOCK_K = 4, 512
    call(
        DEQUANT=True,
        num_warps=2,
    )
"""
        raw = fixture.encode()
        with patch.object(qdq, "UPSTREAM_BLOB", qdq.blob_sha(raw)):
            changed, already = qdq.checked_patch(raw)
            self.assertFalse(already)
            self.assertEqual(qdq.checked_patch(changed), (changed, True))
            self.assertEqual(qdq.transform(changed.decode(), reverse=True), fixture)
            with self.assertRaises(ValueError):
                qdq.checked_patch(changed + b"\n")
