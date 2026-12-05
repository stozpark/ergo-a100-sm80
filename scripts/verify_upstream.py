#!/usr/bin/env python3
"""CPU check against the actual immutable public vLLM sources, not fixtures.

Requires network or --source-root pointing to the reviewed checkout.
No upstream code is executed: validate Git blob IDs, apply patches in
memory and compile Python syntax only.
"""
import argparse
from pathlib import Path
import urllib.request

import patch_sm80_qdq as qdq
import patch_sm80_guard as guard
import patch_sm80_fusion as fusion
import sm80_dockerfile as dockerfile

UPSTREAM = "d6ee23fd2e8e9994ce05127c154f23822e8c1b50"


def read(path, root):
    if root is not None:
        return (root/path).read_bytes()
    url=f"https://raw.githubusercontent.com/vllm-project/vllm/{UPSTREAM}/{path}"
    req=urllib.request.Request(url,headers={"User-Agent":"ergo-sm80-pinned-source-ci"})
    with urllib.request.urlopen(req,timeout=45) as response:
        return response.read()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root",type=Path)
    a=p.parse_args()
    for mod in (qdq,guard,fusion):
        path="vllm/"+mod.REL
        raw=read(path,a.source_root)
        if qdq.blob_sha(raw)!=mod.UPSTREAM_BLOB:
            raise ValueError(f"unreviewed source: {path}")
        patched,already=mod.checked_patch(raw)
        if already or mod.checked_patch(patched)!=(patched,True):
            raise AssertionError(f"patch/idempotence: {path}")
        compile(patched,path,"exec")
        print(f"PASS {path} {mod.UPSTREAM_BLOB}",flush=True)
    raw=read("docker/Dockerfile",a.source_root)
    derived=dockerfile.derive(raw)
    if b"FROM vllm-openai-base AS vllm-openai" not in derived:
        raise AssertionError("lost openai image target")
    print(f"PASS docker/Dockerfile {dockerfile.UPSTREAM_BLOB}",flush=True)


if __name__=="__main__":
    main()
