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

    def test_refuses_unknown_blob(self):
        with self.assertRaises(ValueError):
            qdq.checked_patch(b"unreviewed")

    def test_patch_roundtrip_and_idempotence(self):
        fixture = '''def f():
    def kernel(
        DEQUANT: tl.constexpr,
    ):
        if True:
            xq = xq.to(tl.float8e4nv).to(tl.float32) * descale[:, :, None]
    call(
        DEQUANT=True,
        num_warps=2,
    )
'''
        raw = fixture.encode()
        with patch.object(qdq, "UPSTREAM_BLOB", qdq.blob_sha(raw)):
            changed, already = qdq.checked_patch(raw)
            self.assertFalse(already)
            self.assertEqual(qdq.checked_patch(changed), (changed, True))
            self.assertEqual(qdq.transform(changed.decode(), reverse=True), fixture)
            with self.assertRaises(ValueError):
                qdq.checked_patch(changed + b"\n")
