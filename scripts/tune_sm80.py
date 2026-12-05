#!/usr/bin/env python3
"""Select faster SM80 QDQ variants only after exact GPU parity and timing.

The reference path is mandatory. Candidate rejection never alters model
precision or bypasses QDQ. The final choice is the best common worst-node
score, not a claim of end-to-end throughput improvement.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
from types import SimpleNamespace
import traceback

PROFILES={
    "reference":(False,False,False),
    "fast":(True,False,False),
    "adaptive":(True,True,False),
    "fusion":(False,False,True),
    "fused":(True,True,True),
}
ORDER=list(PROFILES)


def candidate_score(ratios):
    """Reject any case >5% slower, require >=5% median improvement."""
    if not ratios or any(not math.isfinite(r) or r<=0 for r in ratios):
        return 0.
    score=statistics.median(ratios)
    return score if min(ratios)>=1/1.05 and score>=1.05 else 0.


def combine_scores(scores):
    if not scores or any(s.get("reference")!=1. for s in scores):
        raise ValueError("reference profile missing")
    return {p:min(s.get(p,0.) for s in scores) for p in ORDER}


def select_profile(scores):
    if scores.get("reference")!=1.:
        raise ValueError("reference profile missing")
    return max(ORDER,key=lambda p:(scores.get(p,0.),-ORDER.index(p)))


def profile_env(name):
    fast,tile,fused=PROFILES[name]
    return dict(ERGO_QDQ_FAST_ROUND=str(int(fast)),
                ERGO_QDQ_ADAPTIVE_TILE=str(int(tile)),
                ERGO_FUSE_RELU2_QDQ=str(int(fused)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True)
    p.add_argument("--repeats",type=int,default=50)
    a=p.parse_args()
    if a.repeats<10:
        p.error("at least 10 timed iterations")
    import torch
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quant_dequant as qdq
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation,apply_moe_activation
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExpertsBase
    assert torch.cuda.get_device_capability()==(8,0)
    assert (torch.version.cuda or "").startswith("13.")
    torch.manual_seed(4501)
    torch.set_flush_denormal(False)
    cases=[]
    for m,k in ((1,8192),(4,8192),(8,4096),(32,4096),(128,4096),(512,4096)):
        x=(torch.randn(m,k,device="cuda",dtype=torch.float32)*.5).to(torch.bfloat16)
        x[0,:32]=0
        x[0,32:64]=torch.tensor([448,1.0625,1.1875,-1.0625,2**-10,3*2**-10,-0.,0.]*4,
                                device="cuda",dtype=x.dtype)
        x[0,64:96]*=2**-16
        cases.append(x)
    fake_expert=SimpleNamespace(emulate_mxfp8_activations=True)

    def op(x,out,name,relu):
        fast,adapt,fused=PROFILES[name]
        tile=(1,256) if adapt and x.shape[0]<=4 else (4,512)
        if relu and fused:
            # Exercise the actual patched early-return branch. If it falls
            # through to super() on this sentinel, qualification must reject it.
            MarlinExpertsBase.activation(fake_expert,MoEActivation.RELU2_NO_MUL,out,x)
        elif relu:
            apply_moe_activation(MoEActivation.RELU2_NO_MUL,out,x)
            qdq(out,out=out,ergo_sm80_fast_round=fast,ergo_sm80_tile=tile)
        else:
            qdq(x,out=out,ergo_sm80_fast_round=fast,ergo_sm80_tile=tile)
        return out

    def equal(a,b):
        return torch.equal(a.view(torch.int16),b.view(torch.int16))

    def timing(fn):
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        samples=[]
        for _ in range(3):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(a.repeats):
                fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end)*1000/a.repeats)
        return statistics.median(samples)

    result={"device":torch.cuda.get_device_name(),"scores":{"reference":1.},"profiles":{}}
    with torch.inference_mode():
        for name in ORDER[1:]:
            rows=[]
            try:
                for x in cases:
                    for relu in (False,True):
                        ref,out=[torch.empty_like(x) for _ in range(2)]
                        os.environ.update(profile_env("reference"))
                        op(x,ref,"reference",relu)
                        os.environ.update(profile_env(name))
                        op(x,out,name,relu)
                        torch.cuda.synchronize()
                        if not torch.isfinite(ref).all().item() or not equal(ref,out):
                            raise AssertionError(f"parity {tuple(x.shape)} relu={relu}")
                        # Also test the actual aliased activation QDQ path.
                        if not relu:
                            alias=x.clone()
                            fast,adapt,_=PROFILES[name]
                            tile=(1,256) if adapt and x.shape[0]<=4 else (4,512)
                            qdq(alias,out=alias,ergo_sm80_fast_round=fast,ergo_sm80_tile=tile)
                            if not equal(ref,alias):
                                raise AssertionError("in-place parity")
                        os.environ.update(profile_env("reference"))
                        b=timing(lambda:op(x,ref,"reference",relu))
                        os.environ.update(profile_env(name))
                        c=timing(lambda:op(x,out,name,relu))
                        rows.append({"shape":list(x.shape),"relu2":relu,"reference_us":b,
                                     "candidate_us":c,"speedup":b/max(c,1e-9)})
                score=candidate_score([r["speedup"] for r in rows])
                result["scores"][name]=score
                result["profiles"][name]={"score":score,"rows":rows}
            except Exception as e:
                result["scores"][name]=0.
                result["profiles"][name]={"score":0.,"error":repr(e),
                                           "traceback":traceback.format_exc(),"rows":rows}
                # An illegal memory access can poison the CUDA context.
                # Stop instead of pretending fallback is safe if reference fails.
                os.environ.update(profile_env("reference"))
                x=cases[0]
                op(x,torch.empty_like(x),"reference",False)
                torch.cuda.synchronize()
    result["local_selected"]=select_profile(result["scores"])
    Path(a.out).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
