#!/usr/bin/env python3
"""Small independent mathematical reference, NOT a vLLM kernel or patch.

Assumes OCP E2M1 nibbles (low nibble first), UE8M0 exponent per 32 values,
row-major W_up[intermediate, hidden], W_down[hidden, intermediate]. The
actual checkpoint packing and activation-QDQ convention must be checked
against the upstream Ergo implementation before use as a parity oracle.
"""
import numpy as np

MAGNITUDE = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def dequant_mxfp4(packed, scale):
    packed = np.asarray(packed)
    scale = np.asarray(scale)
    if packed.dtype != np.uint8 or scale.dtype != np.uint8:
        raise TypeError("packed data and scales must be uint8")
    if packed.ndim < 1 or packed.shape[-1] % 16 or scale.shape != (*packed.shape[:-1], packed.shape[-1] // 16):
        raise ValueError("need one scale per 32 unpacked values")
    if np.any(scale == 255):
        raise ValueError("UE8M0 reserved NaN scale")
    n = np.stack((packed & 15, packed >> 4), axis=-1).reshape(*packed.shape[:-1], -1)
    sign = np.where(n & 8, -1.0, 1.0).astype(np.float32)
    values = MAGNITUDE[n & 7] * sign
    exponents = np.repeat(scale.astype(np.int32) - 127, 32, axis=-1)
    with np.errstate(over="raise", invalid="raise"):
        return np.ldexp(values, exponents)


def rmsnorm(x, weight, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    if eps <= 0 or weight.shape != (x.shape[-1],):
        raise ValueError("invalid epsilon or normalization scale")
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * weight


def expert(x, up, down, norm, eps=1e-12, qdq=None):
    x, up, down = (np.asarray(t, dtype=np.float64) for t in (x, up, down))
    if up.ndim != 2 or down.shape != (up.shape[1], up.shape[0]) or x.shape[-1] != up.shape[1]:
        raise ValueError("incompatible expert shapes")
    # QDQ must be supplied from a separately verified upstream convention.
    qdq = qdq if qdq is not None else lambda t: t
    h = np.maximum(qdq(x) @ up.T, 0) ** 2
    y = qdq(h) @ down.T
    return rmsnorm(y, norm, eps)


def mixture(x, experts, ids, weights, eps=1e-12, qdq=None):
    """Routing weights must already include normalization and routed scaling."""
    x = np.asarray(x, dtype=np.float64)
    ids = np.asarray(ids)
    weights = np.asarray(weights, dtype=np.float64)
    if x.ndim != 2 or ids.ndim != 2 or ids.shape != weights.shape or ids.shape[0] != len(x):
        raise ValueError("invalid routing shapes")
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= len(experts)):
        raise ValueError("invalid expert ids")
    if not np.all(np.isfinite(weights)):
        raise ValueError("nonfinite routing weights")
    out = np.zeros_like(x)
    for t, (row_ids, row_weights) in enumerate(zip(ids, weights)):
        for i, w in zip(row_ids, row_weights):
            out[t] += w * expert(x[t], *experts[int(i)], eps=eps, qdq=qdq)
    return out
