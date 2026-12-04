#!/usr/bin/env python3
"""Capture candidate Ergo/Marlin source locations from the installed vLLM package."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

PATTERN = re.compile(r"ErgoForCausalLM|Ergo.*Marlin|marlin|mxfp[48]|relu.?2|squared.relu|rms.?norm|sm_?80|sm_?90|hopper|compute_capability|is_device_capability|supports_pp|SupportsPP|flash_attn", re.I)


def audit(root):
    result = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".cu", ".cuh", ".cpp", ".h", ".cmake"):
            continue
        rel = str(path.relative_to(root))
        if not any(s in rel.lower() for s in ("ergo", "marlin", "mxfp", "fused_moe", "flash_attn", "registry")):
            continue
        raw = path.read_bytes()
        lines = raw.decode("utf-8", errors="replace").splitlines()
        if not ("ergo" in rel.lower() or any("ergo" in line.lower() for line in lines) or "marlin" in rel.lower() or "mxfp" in rel.lower()):
            continue
        hits = [{"line": i, "text": line.strip()[:500]} for i, line in enumerate(lines, 1) if PATTERN.search(line)]
        if hits:
            result.append({"file": rel, "sha256": hashlib.sha256(raw).hexdigest(), "hits": hits[:150], "total_hits": len(hits)})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", help="vLLM Python package directory, or upstream checkout")
    p.add_argument("--out", default="reports/source-audit.json")
    a = p.parse_args()
    if a.root:
        root = Path(a.root).resolve()
    else:
        spec = importlib.util.find_spec("vllm")
        if not spec or not spec.submodule_search_locations:
            p.error("vLLM not installed; provide --root")
        root = Path(next(iter(spec.submodule_search_locations)))
    items = audit(root)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"root": str(root), "files": items}, indent=2) + "\n")
    print(f"{len(items)} candidate files; report: {out}")
    if not any("ergo" in x["file"].lower() or any("ErgoForCausalLM" in h["text"] for h in x["hits"]) for x in items):
        raise SystemExit("No Ergo implementation detected; obtain the actual day-0 source")


if __name__ == "__main__":
    main()
