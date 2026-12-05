#!/usr/bin/env python3
"""Architecture-based nominal memory estimate; not a measured allocation."""
import argparse
import json


def estimate(tp, context, seqs=1):
    if tp not in (2,4,8) or not 1<=context<=1048576 or seqs<1:
        raise ValueError("unsupported topology or context")
    h,n,e,l,v,shared,dense=8192,4096,256,64,262144,8192,32768
    gib=2**30
    routed=(l-1)*e*2*h*n*(.5+1/32)+(l-1)*e*h*4
    nonrouted=(l*(h*(64+2*8)*128+h*64*128)+(l-1)*2*h*shared+2*h*dense)*2+2*v*h*4
    resident=routed/16+nonrouted/tp
    kv=2*2*(8//tp)*128*(16*context+48*min(context,512))*seqs
    return {"tp":tp,"dp":16//tp,"ep":16,"context":context,"seqs_per_dp":seqs,
            "routed_gib":routed/gib,"nonrouted_gib":nonrouted/gib,
            "weights_per_gpu_gib":resident/gib,"ideal_kv_per_gpu_gib":kv/gib,
            "nominal_headroom_gib":80-(resident+kv)/gib,
            "warning":"Approximate lower bound; excludes router/norm replication, allocator, NCCL, workspace, activation, repack, cache-page/graph overhead."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tp",type=int,default=4)
    p.add_argument("--context",type=int,default=8192)
    p.add_argument("--seqs",type=int,default=2)
    a=p.parse_args()
    print(json.dumps(estimate(a.tp,a.context,a.seqs),indent=2))
