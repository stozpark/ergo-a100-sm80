#!/usr/bin/env python3
"""Weight-free tests of the actual pinned Ergo/Marlin/FA2 CUDA operators.

Not a full-model or multi-GPU validation. Uses independent torch references.
Any failure exits nonzero; diagnostics have fixed, provisional tolerances.
"""
import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch

EPS = 1e-12
DT = torch.bfloat16


def check(label, actual, expected, rel_limit=.025, peak_limit=.12):
    torch.cuda.synchronize()
    a, b = actual.float(), expected.float()
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise RuntimeError(f"{label}: shape or finite-value failure")
    diff = a - b
    rel = (diff.norm() / b.norm().clamp_min(1e-12)).item()
    peak = (diff.abs().max() / b.abs().max().clamp_min(1e-12)).item()
    report = {"test": label, "relative_l2": rel, "relative_peak": peak,
              "rel_limit": rel_limit, "peak_limit": peak_limit,
              "pass": rel <= rel_limit and peak <= peak_limit}
    print(json.dumps(report), flush=True)
    if not report["pass"]:
        raise AssertionError(label)
    return report


def cpu_qdq(x):
    """CPU E4M3 torch reference from independent scale computation."""
    shape, dtype, device = x.shape, x.dtype, x.device
    z = x.detach().float().cpu().reshape(-1, shape[-1] // 32, 32)
    amax = z.abs().amax(-1).clamp_min(torch.finfo(torch.float32).tiny)
    sb = (torch.ceil(torch.log2(amax / 448.)) + 127.).clamp(0, 254)
    scale = torch.exp2(sb - 127.)
    q = (z / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).float()
    return (q * scale.unsqueeze(-1)).reshape(shape).to(device=device, dtype=dtype)


def dequant(packed, scale):
    """OCP low nibble first, exactly one E8M0 scale byte per 32 values."""
    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6,
                          -0., -.5, -1, -1.5, -2, -3, -4, -6],
                         device=packed.device, dtype=torch.float32)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    values = table[codes]
    return (values * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)).to(DT)


def dense_linear(x, packed, scale):
    # FP32 multiply/accumulate, round output at the BF16 operator boundary.
    w = dequant(packed, scale)
    return (x.float() @ w.float().T).to(DT)


def probe_marlin(e, h, n, m, remote):
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quant_dequant
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe, MarlinExpertsBase
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation, apply_moe_activation
    from vllm.model_executor.layers.fused_moe.post_expert_norm import fused_post_expert_finalize
    from vllm.scalar_type import scalar_types

    device = "cuda"
    # Checkpoint layout, including non-gated w13: [E,N,H/2], not 2*N.
    w1 = torch.randint(0, 256, (e, n, h // 2), device=device, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (e, h, n // 2), device=device, dtype=torch.uint8)
    s1 = torch.randint(112, 118, (e, n, h // 32), device=device, dtype=torch.uint8)
    s2 = torch.randint(112, 118, (e, h, n // 32), device=device, dtype=torch.uint8)
    packed1, packed2, scales1, scales2, _, _ = prepare_moe_mxfp4_layer_for_marlin(
        SimpleNamespace(params_dtype=DT), w1, w2, s1, s2, None, None)
    x = (torch.randn(m, h, device=device) * .5).to(DT)
    total = 2 * e if remote else e
    k = min(total, 8)
    ids = ((torch.arange(m, device=device)[:, None] + torch.arange(k, device=device)[None, :])
           % total).to(torch.int32).contiguous()
    weights = torch.softmax(torch.randn(m, k, device=device), dim=-1) * math.sqrt(8)
    norms = torch.rand(e, h, device=device, dtype=torch.float32) + .5
    emap = None
    if remote:
        emap = torch.full((total,), -1, dtype=torch.int32, device=device)
        emap[::2] = torch.arange(e, dtype=torch.int32, device=device)

    def activate(activation, out, inp, **kwargs):
        if os.getenv("ERGO_FUSE_RELU2_QDQ")=="1" and inp.is_contiguous() and out.is_contiguous() and inp.shape==out.shape:
            MarlinExpertsBase.activation(SimpleNamespace(emulate_mxfp8_activations=True),
                activation,out,inp,**kwargs)
        else:
            apply_moe_activation(activation, out, inp, **kwargs)
            mxfp8_e4m3_quant_dequant(out, out=out)

    def finalize(rows, out, topk_ids, expert_map):
        return fused_post_expert_finalize(
            rows, norms, weights, EPS, 0., False, out,
            topk_ids=topk_ids, expert_map=expert_map, round_routes=True)

    actual = fused_marlin_moe(
        hidden_states=mxfp8_e4m3_quant_dequant(x),
        w1=packed1, w2=packed2, bias1=None, bias2=None,
        w1_scale=scales1, w2_scale=scales2, topk_weights=weights,
        topk_ids=ids, quant_type_id=scalar_types.float4_e2m1f.id,
        global_num_experts=total, activation=MoEActivation.RELU2_NO_MUL,
        activation_func=activate, moe_sum=finalize, expert_map=emap,
        mul_topk_weights_in_gemm2=False)
    # Reference independently unpacks bytes and groups tokens by local expert.
    qx = cpu_qdq(x)
    local_ids = ids if emap is None else emap[ids.long()]
    routes = torch.zeros(m, k, h, dtype=DT, device=device)
    for expert in range(e):
        ti, ki = (local_ids == expert).nonzero(as_tuple=True)
        if not len(ti):
            continue
        up = dense_linear(qx[ti], w1[expert], s1[expert])
        act = cpu_qdq(up.float().clamp_min(0).square().to(DT))
        down = dense_linear(act, w2[expert], s2[expert]).float()
        routes[ti, ki] = (down * torch.rsqrt(down.square().mean(-1, keepdim=True) + EPS)
                          * norms[expert]).to(DT)
    expected = (routes.float() * weights[..., None]).sum(1).to(DT)
    return check(f"marlin_e{e}_h{h}_i{n}_m{m}_remote{remote}", actual, expected)


def probe_finalize():
    from vllm.model_executor.layers.fused_moe.post_expert_norm import fused_post_expert_finalize
    t, k, h = 3, 8, 8192
    ids = torch.arange(k, device="cuda", dtype=torch.int32)[None].expand(t, -1).contiguous()
    emap = torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], device="cuda", dtype=torch.int32)
    weight = torch.rand(4, h, device="cuda") + .5
    tw = torch.softmax(torch.randn(t, k, device="cuda"), -1)
    # Permuted row indices; remote rows are deliberately invalid, not zero-filled.
    perm = torch.arange(t*k, device="cuda", dtype=torch.int32).reshape(t, k).flip(-1).contiguous()
    perm[:, 1::2] = -1
    rows = torch.randn(t*k, h, device="cuda", dtype=DT)
    out = torch.empty(t, h, device="cuda", dtype=DT)
    fused_post_expert_finalize(rows, weight, tw, EPS, 0., False, out,
        topk_ids=ids, expert_map=emap, permuted_idx=perm, round_routes=True)
    ref = torch.zeros(t, h, device="cuda")
    for route in range(0, k, 2):
        x = rows[perm[:, route].long()].float()
        x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
             * weight[route//2]).to(DT).float()
        ref += x * tw[:, route, None]
    return check("per_route_norm_remote_permutation", out, ref.to(DT), .008, .02)


def probe_residual():
    from vllm.models.ergo.nvidia.ops.norm import residual_norm
    b = torch.randn(3, 8192, device="cuda", dtype=DT)
    sh = torch.randn_like(b)
    r = torch.randn(3, 8192, device="cuda", dtype=torch.float32)
    ws = [torch.rand(8192, device="cuda") + .5 for _ in range(5)]
    post, bc, rc, nxt, ss = ws
    ro, proj = residual_norm(b, r, post, bc, rc, nxt, EPS, shared=sh, shared_scale=ss)
    def rms(x):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    b_ref = (b.float() + (rms(sh)*ss).to(DT).float()).to(DT)
    r_ref = bc*rms(b_ref)*post + rc*r
    p_ref = (rms(r_ref)*nxt).to(DT)
    assert ro.dtype == torch.float32 and proj.dtype == DT
    return [check("fp32_residual", ro, r_ref, .0001, .0001),
            check("next_projection", proj, p_ref, .008, .02)]


def probe_attention():
    from vllm import _custom_ops as ops
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    from vllm.vllm_flash_attn.flash_attn_interface import is_fa_version_supported
    assert is_fa_version_supported(2), "FA2 unavailable"
    l, qh, kh, d = 1025, 16, 2, 128  # TP4 actual head geometry
    x = torch.randn(l, qh+2*kh, d, device="cuda", dtype=DT)
    wq, wk = [torch.rand(d, device="cuda") + .5 for _ in range(2)]
    pos = torch.arange(l, device="cuda", dtype=torch.long)
    phase = pos.float()[:, None] * (1000000. ** (-torch.arange(0, d, 2, device="cuda").float()/d))[None]
    cos, sin = phase.cos(), phase.sin()
    cache = torch.cat([cos, sin], -1).contiguous()
    results = []
    for local in (False, True):
        qkv = x.clone().reshape(l, -1)
        ops.fused_qk_norm_rope(qkv, qh, kh, kh, d, EPS, wq, wk,
                             cache if local else None, False, pos if local else None)
        q, k, v = qkv.view(l, qh+2*kh, d).split((qh, kh, kh), dim=1)
        def norm_ref(a, w):
            a = a.float()
            a = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + EPS) * w
            if local:
                even, odd = a[..., ::2], a[..., 1::2]
                a = torch.stack((even*cos[:,None]-odd*sin[:,None],
                                 odd*cos[:,None]+even*sin[:,None]), -1).flatten(-2)
            return a.to(DT)
        q0, k0, v0 = x.split((qh, kh, kh), dim=1)
        results += [check(f"q_norm_rope_{local}", q, norm_ref(q0,wq), .012,.04),
                    check(f"k_norm_rope_{local}", k, norm_ref(k0,wk), .012,.04)]
        torch.testing.assert_close(v, v0, rtol=0, atol=0)
        window = [511, 0] if local else [-1, -1]
        # Nontrivial paged KV layout: reverse physical block order.
        bs = 16
        nb = math.ceil(l / bs)
        bt = torch.arange(nb-1,-1,-1,device="cuda",dtype=torch.int32)[None]
        slots = bt[0,pos//bs].long()*bs + pos%bs
        kc = torch.zeros(nb, bs, kh, d, device="cuda", dtype=DT)
        vc = torch.zeros_like(kc)
        scale = torch.ones((), device="cuda", dtype=torch.float32)
        ops.reshape_and_cache_flash(k.contiguous(),v.contiguous(),kc,vc,slots,"auto",scale,scale)
        torch.testing.assert_close(kc.view(-1,kh,d)[slots],k,rtol=0,atol=0)
        torch.testing.assert_close(vc.view(-1,kh,d)[slots],v,rtol=0,atol=0)
        for nquery in (l, 17, 1):
            # Exercise both non-paged prefill and paged decode/chunked prefill.
            qq = q[-nquery:].contiguous()
            cuq = torch.tensor([0,nquery],device="cuda",dtype=torch.int32)
            cuk = torch.tensor([0,l],device="cuda",dtype=torch.int32)
            kwargs = dict(max_seqlen_q=nquery,cu_seqlens_q=cuq,max_seqlen_k=l,
                          causal=True,window_size=window,fa_version=2)
            if nquery == l:
                a = flash_attn_varlen_func(qq,k.contiguous(),v.contiguous(),cu_seqlens_k=cuk,**kwargs)
            else:
                a = flash_attn_varlen_func(qq,kc,vc,seqused_k=cuk[1:].contiguous(),block_table=bt,**kwargs)
            # Direct dense GQA with the exact bottom-right causal/window mask.
            kk = k.float().repeat_interleave(qh//kh,dim=1)
            vv = v.float().repeat_interleave(qh//kh,dim=1)
            scores = torch.einsum("thd,shd->hts",qq.float(),kk)/math.sqrt(d)
            dist = pos[-nquery:,None]-pos[None,:]
            mask = (dist>=0)&((dist<=511) if local else True)
            scores.masked_fill_(~mask[None],float("-inf"))
            b = torch.einsum("hts,shd->thd",scores.softmax(-1),vv).to(DT)
            results.append(check(f"fa2_local{local}_query{nquery}",a,b,.012,.04))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--production-shapes", action="store_true",
                   help="Include real H8192/N4096 with 16 local experts")
    p.add_argument("--output", default="reports/kernel-probe.json")
    a = p.parse_args()
    assert (torch.version.cuda or "").startswith("13."), torch.version.cuda
    assert torch.cuda.get_device_capability() == (8,0)
    torch.set_flush_denormal(False)
    torch.manual_seed(1325)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    results = []
    with torch.inference_mode():
        for m in (1,3,33):
            results.append(probe_marlin(4,256,256,m,False))
            results.append(probe_marlin(4,256,256,m,True))
        if a.production_shapes:
            results.append(probe_marlin(16,8192,4096,17,True))
        results.append(probe_finalize())
        results.extend(probe_residual())
        results.extend(probe_attention())
    path = Path(a.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({"device":torch.cuda.get_device_name(),"torch":torch.__version__,
                               "cuda":torch.version.cuda,"results":results},indent=2)+"\n")
    print(f"Kernel probes PASS: {len(results)} comparisons")


if __name__ == "__main__":
    main()
