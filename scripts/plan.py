#!/usr/bin/env python3
"""Build an explicit 16-GPU vLLM launch plan; no vLLM/GPU required."""
import argparse
import os
import shlex
import sys


def command(node, head, model, tp=4, length=8192, seqs=2, port=8000,
            rpc=13345, util=0.85, batched=1024, nodes=2, tools=False):
    if nodes not in (1, 2) or not 0 <= node < nodes:
        raise ValueError("Expected one 16-GPU node or two 8-GPU nodes")
    if not head or not model:
        raise ValueError("head and model are required")
    local_gpus = 16 // nodes
    if tp not in (2, 4, 8) or local_gpus % tp:
        raise ValueError("TP must divide local GPUs and the 8 KV heads")
    if not 0 < length <= 1048576 or seqs < 1 or batched < 1 or not 0 < util < 1:
        raise ValueError("Invalid context, concurrency, batch or memory utilization")
    if not 0 < port < 65536 or not 0 < rpc < 65536 or port == rpc:
        raise ValueError("Invalid ports")
    dp = 16 // tp
    local_dp = local_gpus // tp
    args = ["vllm", "serve", model, "--tensor-parallel-size", str(tp),
            "--data-parallel-size", str(dp), "--data-parallel-size-local", str(local_dp),
            "--data-parallel-address", head, "--data-parallel-rpc-port", str(rpc),
            "--enable-expert-parallel", "--all2all-backend", "allgather_reducescatter",
            "--moe-backend", "marlin", "--attention-backend", "FLASH_ATTN",
            "--attention-config.flash_attn_version=2", "--dtype", "bfloat16",
            "--load-format", "safetensors", "--safetensors-load-strategy", "lazy",
            "--kv-cache-dtype", "auto", "--gpu-memory-utilization", str(util),
            "--max-model-len", str(length), "--max-num-seqs", str(seqs),
            "--max-num-batched-tokens", str(batched), "--enforce-eager",
            "--disable-custom-all-reduce", "--served-model-name", "ergo",
            "--reasoning-parser", "ergo"]
    if tools:
        args += ["--tool-call-parser", "ergo",
                 "--enable-auto-tool-choice"]
    if node:
        args += ["--data-parallel-start-rank", str(node * local_dp), "--headless"]
    else:
        host = os.getenv("API_HOST", "127.0.0.1")
        if host not in ("127.0.0.1", "localhost", "::1") and not os.getenv("VLLM_API_KEY"):
            raise ValueError("Set VLLM_API_KEY before binding outside loopback")
        args += ["--host", host, "--port", str(port)]
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--node", type=int, required=True)
    p.add_argument("--nodes", type=int, default=2)
    p.add_argument("--head", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--seqs", type=int, default=2)
    p.add_argument("--batched", type=int, default=1024)
    p.add_argument("--util", type=float, default=.85)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--rpc", type=int, default=13345)
    p.add_argument("--tools", action="store_true")
    p.add_argument("--exec", action="store_true")
    a = p.parse_args()
    args = command(a.node, a.head, a.model, a.tp, a.length, a.seqs, a.port,
                   a.rpc, a.util, a.batched, a.nodes, a.tools)
    if a.exec:
        os.environ.setdefault("VLLM_USE_RUST_FRONTEND", "0")
        print(shlex.join(args), file=sys.stderr, flush=True)
        os.execvp(args[0], args)
    print(shlex.join(args))


if __name__ == "__main__":
    main()
