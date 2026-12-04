#!/usr/bin/env python3
"""Fail closed on wrong device, runtime, missing Ergo or backend CLI options."""
import argparse
import importlib.metadata
import json
import os
import pathlib
import subprocess
import sys


def validate_config(path):
    cfg = json.loads(pathlib.Path(path).read_text())
    expected = {"model_type": "ergo", "num_hidden_layers": 64,
                "num_attention_heads": 64, "num_key_value_heads": 8,
                "head_dim": 128, "num_experts": 256, "num_experts_per_tok": 8,
                "global_attention_every_n_layers": 4, "local_attention_window": 512,
                "moe_expert_output_rms_norm": True}
    for k, v in expected.items():
        if cfg.get(k) != v:
            raise ValueError(f"unexpected {k}: {cfg.get(k)!r}; expected {v!r}")
    if cfg.get("quantization_config", {}).get("quant_method") != "mxfp4":
        raise ValueError("Initial port requires the original MXFP4 checkpoint")
    if "ErgoForCausalLM" not in cfg.get("architectures", []):
        raise ValueError("ErgoForCausalLM missing")
    return cfg


def check_snapshot(model):
    root = pathlib.Path(model)
    validate_config(root / "config.json")
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        raise ValueError("missing model.safetensors.index.json")
    data = json.loads(index.read_text())
    names = set(data["weight_map"].values())
    if not names:
        raise ValueError("empty weight map")
    size = 0
    for name in sorted(names):
        if pathlib.Path(name).name != name:
            raise ValueError("unexpected shard path")
        p = root / name
        if not p.is_file() or p.stat().st_size < 1024:
            raise ValueError(f"missing/truncated shard: {name}")
        size += p.stat().st_size
    if size < 550_000_000_000:
        raise ValueError(f"checkpoint unexpectedly small: {size} bytes")
    return {"shards": len(names), "bytes": size}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, choices=(8, 16), default=8)
    p.add_argument("--model", required=True, help="Local, pinned checkpoint directory")
    p.add_argument("--min-free-gib", type=float, default=55)
    p.add_argument("--report", default="reports/preflight.json")
    a = p.parse_args()
    result = {"errors": [], "gpus": [], "model": a.model}
    errors = result["errors"]
    try:
        result["checkpoint"] = check_snapshot(a.model)
    except Exception as e:
        errors.append(f"checkpoint: {e}")
    try:
        import torch
        result["torch"] = torch.__version__
        result["cuda_runtime"] = torch.version.cuda
        result["torch_arch_list"] = torch.cuda.get_arch_list()
        if not (torch.version.cuda or "").startswith("13."):
            errors.append("PyTorch CUDA runtime must be 13.x (nvidia-smi alone is insufficient)")
        if torch.cuda.device_count() != a.gpus:
            errors.append(f"expected {a.gpus} visible GPUs, found {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            item = {"index": i, "name": prop.name, "cc": [prop.major, prop.minor],
                    "free_gib": free / 2**30, "total_gib": total / 2**30}
            result["gpus"].append(item)
            if (prop.major, prop.minor) != (8, 0) or "A100" not in prop.name or total < 75 * 2**30:
                errors.append(f"GPU {i}: requires A100 80GB SM80")
            if free < a.min_free_gib * 2**30:
                errors.append(f"GPU {i}: insufficient free memory for initial test")
            # Test actual BF16 GEMM, not just architecture metadata.
            with torch.cuda.device(i):
                x = torch.ones((128, 128), dtype=torch.bfloat16, device=f"cuda:{i}")
                y = x @ x
                torch.cuda.synchronize(i)
                if not torch.all(y == 128).item():
                    errors.append(f"GPU {i}: incorrect BF16 GEMM")
                del x, y
        torch.cuda.empty_cache()
    except Exception as e:
        errors.append(f"torch/CUDA: {type(e).__name__}: {e}")
    try:
        result["vllm"] = importlib.metadata.version("vllm")
        from vllm import ModelRegistry
        if "ErgoForCausalLM" not in ModelRegistry.get_supported_archs():
            errors.append("Installed vLLM lacks Ergo registration")
    except Exception as e:
        errors.append(f"vLLM registry: {type(e).__name__}: {e}")
    try:
        proc = subprocess.run(["vllm", "serve", "--help=all"], text=True,
                              capture_output=True, timeout=90)
        help_text = proc.stdout + proc.stderr
        if proc.returncode:
            errors.append("vllm serve --help=all failed")
        for term in ("--moe-backend", "marlin", "FLASH_ATTN", "allgather_reducescatter",
                     "--data-parallel-start-rank", "--headless", "--disable-custom-all-reduce"):
            if term not in help_text:
                errors.append(f"vLLM CLI missing: {term}")
    except Exception as e:
        errors.append(f"CLI: {e}")
    for name, args in (("driver", ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
                       ("topology", ["nvidia-smi", "topo", "-m"])):
        try:
            proc = subprocess.run(args, text=True, capture_output=True, timeout=20, check=True)
            result[name] = proc.stdout.strip()
            if name == "driver" and any(int(v.split(".")[0]) < 580 for v in proc.stdout.splitlines() if v):
                errors.append("NVIDIA driver branch R580+ required for CUDA 13.x")
        except Exception as e:
            errors.append(f"{name}: {e}")
    out = pathlib.Path(a.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
