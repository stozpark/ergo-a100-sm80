#!/usr/bin/env python3
"""Resolve, validate and lock a CUDA13 SM80 runtime. Host-side, Linux/Docker.

An upstream registry digest is distinct from a local Docker image ID.
Run both nodes against one shared ERGO_RUNTIME_DIR for automatic build/export
fallback. No sudo, host driver installation, mutable-tag serving or auto deletion.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from sm80_dockerfile import derive

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM="d6ee23fd2e8e9994ce05127c154f23822e8c1b50"
DOCKERFILE_BLOB="f610be980ff30af42f99a56e9613446257746213"
OFFICIAL="vllm/vllm-openai:amazon-fmr-ergo"
BUILD_BASE="pytorch/manylinux2_28-builder:cuda13.2-9f3983c9d680f3cc243dfa0524efcb881be7869e"
FINAL_BASE="nvidia/cuda:13.2.1-base-ubuntu24.04"
SHA=re.compile(r"sha256:[0-9a-f]{64}\Z")
DIGEST=re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}\Z")


def log(msg):
    print(msg,file=sys.stderr,flush=True)


def run(args,capture=False,env=None,timeout=None):
    log("+ "+" ".join(map(str,args)))
    proc=subprocess.run(list(map(str,args)),check=True,env=env,
        stdout=subprocess.PIPE if capture else sys.stderr,
        stderr=None,text=True,timeout=timeout)
    return proc.stdout.strip() if capture else None


def inspect_image(ref):
    result=json.loads(run(["docker","image","inspect",ref],capture=True))
    if len(result)!=1 or not SHA.fullmatch(result[0]["Id"]):
        raise ValueError("invalid Docker image inspect response")
    return result[0]


def image_present(ref):
    return subprocess.run(["docker","image","inspect",ref],stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL).returncode==0


def choose_digest(info, repository):
    names=[d for d in info.get("RepoDigests") or [] if DIGEST.fullmatch(d)
           and d.split("@")[0] in (repository,"docker.io/"+repository)]
    if not names:
        raise ValueError(f"No immutable registry digest for {repository}")
    return sorted(set(names))[0]


def pull_locked(tag):
    run(["docker","pull",tag])
    info=inspect_image(tag)
    digest=choose_digest(info,tag.rsplit(":",1)[0])
    if inspect_image(digest)["Id"]!=info["Id"]:
        raise ValueError("tag/digest resolved to different local images")
    return digest,info["Id"]


def probe(ref):
    # Checks runtime/imports and exact patch source without modifying the image.
    # Full CUDA/operator execution is deferred to the integrated qualification.
    out=run(["docker","run","--rm","--gpus","all","--ipc=host",
        "--entrypoint","python","-v",str(ROOT)+":/work:ro","-w","/work",
        ref,"scripts/probe_runtime_image.py"],capture=True,timeout=300)
    log(out)
    lines=[l[len("ERGO_RUNTIME_JSON="):] for l in out.splitlines() if l.startswith("ERGO_RUNTIME_JSON=")]
    if len(lines)!=1:
        raise RuntimeError("runtime probe did not emit a unique successful record")
    result=json.loads(lines[0])
    if not result["cuda"].startswith("13.") or "sm_80" not in result["archs"]:
        raise RuntimeError("image is not CUDA13/SM80")
    return result


def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path,obj):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")
    os.replace(tmp,path)


def ensure_locked(lock,directory):
    ref,image_id=lock["image"],lock["image_id"]
    if not SHA.fullmatch(image_id):
        raise ValueError("bad image ID in runtime lock")
    if lock["upstream"]!=UPSTREAM or lock["schema"]!=1:
        raise ValueError("runtime lock belongs to a different reviewed upstream; use a fresh runtime directory")
    if lock["kind"]=="registry":
        if not DIGEST.fullmatch(ref):
            raise ValueError("invalid locked registry digest")
        if not image_present(ref):
            run(["docker","pull",ref])
    elif lock["kind"]=="built":
        if ref!=image_id:
            raise ValueError("local image ID must equal locked ID")
        if not image_present(ref):
            archive=directory/"sm80-runtime.tar"
            if not archive.is_file() or sha_file(archive)!=lock["archive_sha256"]:
                raise ValueError("missing or corrupted locked runtime archive")
            run(["docker","load","-i",archive])
    else:
        raise ValueError("unknown runtime kind")
    if inspect_image(ref)["Id"]!=image_id:
        raise RuntimeError("local image differs from locked image ID")
    result=probe(ref)
    for field in ("cuda","torch","vllm","triton"):
        if result[field]!=lock["probe"][field]:
            raise RuntimeError(f"runtime version mismatch: {field}")
    return image_id


def build(directory,args):
    # Exact source commit and exact Dockerfile, with pinned base image digests.
    build_base,_=pull_locked(BUILD_BASE)
    final_base,_=pull_locked(FINAL_BASE)
    source=directory/"upstream"
    if not source.exists():
        tmp=Path(tempfile.mkdtemp(prefix="source-",dir=directory))
        try:
            run(["git","init",tmp])
            run(["git","-C",tmp,"remote","add","origin","https://github.com/vllm-project/vllm.git"])
            run(["git","-C",tmp,"fetch","--depth=1","origin",UPSTREAM])
            run(["git","-C",tmp,"checkout","--detach","FETCH_HEAD"])
            os.rename(tmp,source)
        except BaseException:
            log(f"Source preparation failed; partial files retained at {tmp}")
            raise
    if run(["git","-C",source,"rev-parse","HEAD"],capture=True)!=UPSTREAM:
        raise RuntimeError("unexpected upstream checkout")
    if run(["git","-C",source,"status","--porcelain"],capture=True):
        raise RuntimeError("upstream checkout is dirty; use fresh runtime directory")
    if run(["git","-C",source,"hash-object","docker/Dockerfile"],capture=True)!=DOCKERFILE_BLOB:
        raise RuntimeError("unexpected upstream Dockerfile")
    # Keep the upstream checkout clean; BuildKit only builds reachable stages.
    # The derived file removes the otherwise unconditional DeepEP extension
    # build/install, which targets SM90a/SM100a rather than our NCCL backend.
    dockerfile=directory/"Dockerfile.sm80"
    dockerfile.write_bytes(derive((source/"docker/Dockerfile").read_bytes()))
    env={**os.environ,"DOCKER_BUILDKIT":"1"}
    tag="ergo-sm80-local:d6ee23f-cu132"
    cmd=["docker","build","--progress=plain","--file",dockerfile,
         "--target","vllm-openai","--tag",tag,
         "--build-arg","CUDA_VERSION=13.2.1",
         "--build-arg","BUILD_BASE_IMAGE="+build_base,
         "--build-arg","FINAL_BASE_IMAGE="+final_base,
         "--build-arg","torch_cuda_arch_list=8.0",
         "--build-arg","VLLM_USE_PRECOMPILED=",
         "--build-arg",f"max_jobs={args.max_jobs}",
         "--build-arg",f"nvcc_threads={args.nvcc_threads}",source]
    run(cmd,env=env,timeout=args.build_timeout)
    image_id=inspect_image(tag)["Id"]
    result=probe(image_id)
    archive=directory/"sm80-runtime.tar"
    tmp=directory/"sm80-runtime.tar.tmp"
    run(["docker","save","-o",tmp,image_id],timeout=args.build_timeout)
    digest=sha_file(tmp)
    os.replace(tmp,archive)
    return {"schema":1,"kind":"built","image":image_id,"image_id":image_id,
        "upstream":UPSTREAM,"build_base":build_base,"final_base":final_base,
        "archive_sha256":digest,"dockerfile_sha256":sha_file(dockerfile),"probe":result}


def prepare(args):
    directory=Path(args.runtime_dir).expanduser().resolve()
    directory.mkdir(parents=True,exist_ok=True)
    run(["docker","info","--format","{{.ServerVersion}}"],capture=True)
    # A host driver failure cannot be repaired by building another image.
    drivers=run(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],capture=True)
    if not drivers or any(int(x.strip().split(".")[0])<580 for x in drivers.splitlines()):
        raise RuntimeError("Host needs an NVIDIA R580+ driver for CUDA 13")
    # Linux file lock prevents two builds if the directory is shared (requires
    # a filesystem implementing advisory locks). Never refresh an existing lock.
    with (directory/".prepare.lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        lockfile=directory/"runtime-lock.json"
        if lockfile.is_file():
            lock=json.loads(lockfile.read_text())
            return ensure_locked(lock,directory)
        try:
            digest,image_id=pull_locked(OFFICIAL)
            result=probe(image_id)
            lock={"schema":1,"kind":"registry","image":digest,"image_id":image_id,
                  "upstream":UPSTREAM,"probe":result}
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
            log(f"Official image could not be qualified: {e}")
            if args.no_build:
                raise RuntimeError("automatic source build disabled") from e
            if args.nodes>1 and not args.shared_runtime:
                raise RuntimeError("Multi-node build fallback needs ERGO_RUNTIME_DIR on a shared filesystem and ERGO_SHARED_RUNTIME=1; otherwise nodes could build different image IDs") from e
            lock=build(directory,args)
        atomic_json(lockfile,lock)
        log(f"Runtime locked: {lockfile}")
        return lock["image_id"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",default=os.getenv("ERGO_RUNTIME_DIR",str(ROOT/".runtime")))
    p.add_argument("--nodes",type=int,choices=(1,2),default=int(os.getenv("NNODES","2")))
    p.add_argument("--shared-runtime",action="store_true",default=os.getenv("ERGO_SHARED_RUNTIME")=="1")
    p.add_argument("--no-build",action="store_true",default=os.getenv("ERGO_NO_BUILD")=="1")
    p.add_argument("--max-jobs",type=int,default=int(os.getenv("ERGO_BUILD_JOBS","4")))
    p.add_argument("--nvcc-threads",type=int,default=int(os.getenv("ERGO_NVCC_THREADS","2")))
    p.add_argument("--build-timeout",type=int,default=int(os.getenv("ERGO_BUILD_TIMEOUT","28800")))
    a=p.parse_args()
    if min(a.max_jobs,a.nvcc_threads,a.build_timeout)<1:
        p.error("positive build settings required")
    # stdout is reserved for the immutable local image ID used by container.sh.
    print(prepare(a))

if __name__=="__main__":
    main()
