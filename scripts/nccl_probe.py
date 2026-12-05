#!/usr/bin/env python3
"""Run with torchrun on all GPUs before launching vLLM."""
import datetime
import json
import os
import torch
import torch.distributed as dist


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=120))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        assert world == 16, f"expected 16 GPUs, got {world}"
        device = torch.device("cuda", local_rank)
        x = torch.full((4096,), rank + 1, dtype=torch.float32, device=device)
        dist.all_reduce(x)
        assert torch.all(x == world * (world + 1) / 2).item(), "all-reduce mismatch"
        y = torch.full((256,), rank, dtype=torch.float32, device=device)
        gathered = torch.empty(world * y.numel(), device=device, dtype=y.dtype)
        dist.all_gather_into_tensor(gathered, y)
        expected = torch.arange(world, dtype=y.dtype, device=device).repeat_interleave(y.numel())
        assert torch.equal(gathered, expected), "all-gather mismatch"
        z = torch.empty_like(y)
        dist.reduce_scatter_tensor(z, gathered)
        assert torch.all(z == world * rank).item(), "reduce-scatter mismatch"
        torch.cuda.synchronize()
        fingerprint = os.getenv("SNAPSHOT_FINGERPRINT")
        if fingerprint:
            raw = bytes.fromhex(fingerprint)
            assert len(raw) == 32
            digest = torch.tensor(list(raw), dtype=torch.uint8, device=device)
            all_digests = torch.empty(world * 32, dtype=torch.uint8, device=device)
            dist.all_gather_into_tensor(all_digests, digest)
            assert torch.equal(all_digests.view(world,32), digest.expand(world,32)), "snapshot fingerprint differs across ranks"
        run_fingerprint = os.getenv("ERGO_RUN_FINGERPRINT")
        if run_fingerprint:
            raw = bytes.fromhex(run_fingerprint)
            assert len(raw) == 32
            digest = torch.tensor(list(raw), dtype=torch.uint8, device=device)
            gathered = torch.empty(world * 32, dtype=torch.uint8, device=device)
            dist.all_gather_into_tensor(gathered, digest)
            assert torch.equal(gathered.view(world,32), digest.expand(world,32)), "run code/runtime/launch configuration differs across ranks"
        from tune_sm80 import ORDER, select_profile
        scores = json.loads(os.getenv("ERGO_OPT_SCORES",'{"reference":1.0}'))
        assert scores.get("reference")==1.0
        votes = torch.tensor([scores.get(p,0.) for p in ORDER],device=device,dtype=torch.float32)
        dist.all_reduce(votes,op=dist.ReduceOp.MIN)
        common = dict(zip(ORDER,votes.cpu().tolist()))
        selected = select_profile(common)
        if local_rank == 0 and os.getenv("ERGO_OPT_RESULT"):
            from pathlib import Path
            Path(os.environ["ERGO_OPT_RESULT"]).write_text(json.dumps({"scores":common,"selected":selected})+"\n")
        print(json.dumps({"rank": rank, "world": world, "status": "PASS", "optimization":selected,
                          "snapshot_fingerprint": fingerprint, "run_fingerprint": run_fingerprint}), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
