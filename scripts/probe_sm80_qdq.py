#!/usr/bin/env python3
"""Actual SM80/CUDA 13 QDQ parity gate; no model weights required."""
import torch

def main():
    assert (torch.version.cuda or "").startswith("13."), torch.version.cuda
    assert torch.cuda.get_device_capability() == (8, 0)
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        _mxfp8_e4m3_quantize_torch, mxfp8_e4m3_quant_dequant,
    )
    torch.set_flush_denormal(False)
    gen = torch.Generator().manual_seed(420)
    cases = 0
    for dtype in (torch.bfloat16, torch.float32):
        for m, k in ((1, 32), (3, 544), (17, 8192), (64, 1056)):
            x = (torch.randn(m, k, generator=gen) * 7).reshape(m, k // 32, 32)
            p = torch.randint(-16, 17, (m, k // 32, 1), generator=gen)
            x = (x * torch.exp2(p.float())).reshape(m, k)
            x[0, :32] = 0
            if k >= 64:
                x[0, 32:64] = torch.linspace(-1, 1, 32)
                x[0, 32:40] = torch.tensor([448., 1.0625, 1.1875, -1.0625, 2**-10, 3*2**-10, -0., 0.])
            x = x.to(dtype).contiguous()
            q, scales = _mxfp8_e4m3_quantize_torch(x)
            scale = torch.exp2(scales.float() - 127)
            ref = (q.float().reshape(m, k // 32, 32) * scale.unsqueeze(-1)).reshape(m, k).to(dtype)
            xg = x.cuda()
            actual = mxfp8_e4m3_quant_dequant(xg)
            torch.cuda.synchronize()
            torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0)
            alias = xg.clone()
            out = mxfp8_e4m3_quant_dequant(alias, out=alias)
            assert out.data_ptr() == alias.data_ptr()
            torch.testing.assert_close(alias.cpu(), ref, rtol=0, atol=0)
            cases += 1
    print(f"SM80 QDQ parity PASS: {cases} shape/dtype combinations")

if __name__ == "__main__":
    main()
