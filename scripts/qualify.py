#!/usr/bin/env python3
"""One allocation, staged weight-free probes, 16-rank NCCL and API qualification.

Run once per node. No SSH, downloads, automatic fallback or destructive cleanup.
The head exits after the API tests; peer may need operator Ctrl-C after head exits.
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

from qualify_api import ready
from tune_sm80 import ORDER, combine_scores, profile_env

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)


def stop_group(proc):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


def code_fingerprint():
    h = hashlib.sha256()
    for path in sorted((ROOT/"scripts").glob("*")):
        if path.is_file() and path.suffix in (".py",".sh"):
            h.update(path.name.encode()+b"\0"+hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def launch_fingerprint(env, runtime):
    names = {"TP":"4","MAX_MODEL_LEN":"8192","MAX_NUM_SEQS":"2",
             "MAX_BATCHED_TOKENS":"1024","GPU_MEMORY_UTILIZATION":"0.85",
             "API_PORT":"8000","DP_RPC_PORT":"13345","NCCL_PORT":"29500",
             "ERGO_AUTOTUNE":"1","ERGO_OPT_PROFILE":"auto"}
    keys = {k:env.get(k,v) for k,v in names.items()}
    keys.update({"HEAD_ADDR":env["HEAD_ADDR"],"NNODES":env.get("NNODES","2"),
                 "QUALIFY_ID":env["QUALIFY_ID"],"image":env.get("ERGO_IMAGE_ID","native"),
                 "code_sha256":code_fingerprint(),"torch":runtime["torch"],
                 "cuda":runtime["cuda_runtime"],"vllm":runtime["vllm"],
                 "triton":metadata.version("triton")})
    return hashlib.sha256(json.dumps(keys,sort_keys=True).encode()).hexdigest(),keys


def local_devices(env, count, all_local):
    devices = env.get("CUDA_VISIBLE_DEVICES")
    choices = devices.split(",") if devices is not None else [str(i) for i in range(count)]
    if len(choices)!=count or any(not d.strip() for d in choices):
        raise ValueError("CUDA_VISIBLE_DEVICES must list exactly the allocated local GPUs")
    return choices if all_local else choices[:1]


class Session:
    def __init__(self, report, env):
        self.report, self.env = report, env
        self.state = {"status":"RUNNING","stages":[],"current":None}
        self.deadline = time.monotonic()+int(env.get("SESSION_TIMEOUT","14400"))
        self.active = None
        self.save()

    def save(self):
        write_json(self.report/"status.json",self.state)

    def remaining(self):
        n = self.deadline-time.monotonic()
        if n<=0:
            raise TimeoutError("qualification session deadline exceeded")
        return n

    def run(self, name, args, env=None, timeout=None):
        self.state["current"]=name
        self.save()
        print(f"[qualification] {name}; log: {self.report/name}.log",flush=True)
        start = time.monotonic()
        with (self.report/(name+".log")).open("w") as log:
            self.active = subprocess.Popen(args,cwd=ROOT,env=env or self.env,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                remaining = self.remaining()
                rc = self.active.wait(timeout=min(remaining,timeout) if timeout else remaining)
                if rc:
                    raise subprocess.CalledProcessError(rc,args)
            finally:
                stop_group(self.active)
                self.active=None
        self.state["stages"].append({"name":name,"status":"PASS","seconds":time.monotonic()-start})
        self.save()

    def close(self):
        stop_group(self.active)
        self.active=None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-only",action="store_true")
    a=parser.parse_args()
    env=os.environ.copy()
    env.setdefault("NNODES","2")
    env.setdefault("NCCL_DEBUG","INFO")
    env["VLLM_USE_RUST_FRONTEND"]="0"
    env["VLLM_STRICT_QUANT_SCHEME"]="0"
    env["HF_HUB_OFFLINE"]="1"
    env["TRANSFORMERS_OFFLINE"]="1"
    env.update(profile_env("reference"))
    rank=int(env["NODE_RANK"])
    nodes=int(env["NNODES"])
    ident=env["QUALIFY_ID"]
    if nodes not in (1,2) or rank not in range(nodes) or not re.fullmatch(r"[A-Za-z0-9_-]+",ident):
        parser.error("invalid NNODES/NODE_RANK/QUALIFY_ID")
    if not env.get("HEAD_ADDR"):
        parser.error("HEAD_ADDR required")
    kernel_only=a.kernel_only or env.get("KERNEL_ONLY")=="1"
    if not kernel_only and not env.get("MODEL_DIR"):
        parser.error("MODEL_DIR required")
    if env.get("NET_IFACE"):
        env["GLOO_SOCKET_IFNAME"]=env["NET_IFACE"]
        env["NCCL_SOCKET_IFNAME"]="="+env["NET_IFACE"]
    report=ROOT/"reports"/ident/f"node{rank}"
    report.mkdir(parents=True,exist_ok=False)
    count=16//nodes
    s=Session(report,env)
    server=None
    def interrupt(signum,frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM,interrupt)
    try:
        s.run("runtime",[PY,"scripts/preflight.py","--gpus",str(count),"--report",str(report/"runtime.json")])
        s.run("source_audit",[PY,"scripts/audit_source.py","--out",str(report/"source-audit.json")])
        for name in ("qdq","guard","fusion"):
            s.run(f"check_{name}",[PY,f"scripts/patch_sm80_{name}.py"])
        for name in ("qdq","guard","fusion"):
            s.run(f"apply_{name}",[PY,f"scripts/patch_sm80_{name}.py","--apply"])
        votes=[]
        devices=local_devices(env,count,env.get("ALL_LOCAL_GPUS")=="1")
        for i,device in enumerate(devices):
            one={**env,"CUDA_VISIBLE_DEVICES":device}
            s.run(f"qdq_gpu{i}",[PY,"scripts/probe_sm80_qdq.py"],env=one)
            args=[PY,"scripts/probe_ergo_kernels.py","--output",str(report/f"kernels-gpu{i}.json")]
            if env.get("PRODUCTION_SHAPES","1")!="0":
                args.append("--production-shapes")
            s.run(f"kernels_gpu{i}",args,env=one)
            if env.get("ERGO_AUTOTUNE","1")=="1":
                tune=report/f"tune-gpu{i}.json"
                s.run(f"tune_gpu{i}",[PY,"scripts/tune_sm80.py","--out",str(tune)],env=one)
                votes.append(json.loads(tune.read_text())["scores"])
        scores=combine_scores(votes) if votes else {"reference":1.}
        requested=env.get("ERGO_OPT_PROFILE","auto")
        if requested!="auto":
            if requested not in ORDER:
                raise ValueError("unknown ERGO_OPT_PROFILE")
            scores={p:v for p,v in scores.items() if p in ("reference",requested)}
        env["ERGO_OPT_SCORES"]=json.dumps(scores)
        env["ERGO_OPT_RESULT"]=str(report/"optimization.json")
        if kernel_only:
            s.state.update(status="PASS_KERNEL_ONLY",current=None)
            return
        args=[PY,"scripts/preflight.py","--gpus",str(count),"--model",env["MODEL_DIR"],
              "--report",str(report/"preflight.json"),
              "--memory-utilization",env.get("GPU_MEMORY_UTILIZATION","0.85")]
        if env.get("FULL_HASH")=="1":
            args.append("--full-hash")
        s.run("checkpoint",args)
        pre=json.loads((report/"preflight.json").read_text())
        env["SNAPSHOT_FINGERPRINT"]=pre["checkpoint"]["fingerprint"]
        digest,config=launch_fingerprint(env,pre)
        env["ERGO_RUN_FINGERPRINT"]=digest
        write_json(report/"run-config.json",config)
        s.run("nccl",[PY,"-m","torch.distributed.run","--nnodes",str(nodes),
            "--nproc-per-node",str(count),"--node-rank",str(rank),
            "--master-addr",env["HEAD_ADDR"],"--master-port",env.get("NCCL_PORT","29500"),
            "--rdzv-conf","timeout=300","scripts/nccl_probe.py"])
        selected=json.loads((report/"optimization.json").read_text())["selected"]
        env.update(profile_env(selected))
        print(f"All-rank optimization selection: {selected}",flush=True)
        s.state["optimization"]=selected
        # Validate the selected profile through actual synthetic Marlin GEMMs
        # and finalize hooks on the same tested devices before model loading.
        if selected!="reference":
            for i,device in enumerate(devices):
                one={**env,"CUDA_VISIBLE_DEVICES":device}
                args=[PY,"scripts/probe_ergo_kernels.py","--output",str(report/f"optimized-gpu{i}.json")]
                if env.get("PRODUCTION_SHAPES","1")!="0":
                    args.append("--production-shapes")
                s.run(f"optimized_gpu{i}",args,env=one)
        env.update(ERGO_QUALIFIED_PREFLIGHT="1",ERGO_SM80_REQUIRE_MARLIN="1",
            TOOLS="1",API_HOST="127.0.0.1",SERVE_LOG=str(report/"serve.log"))
        env.pop("DRY_RUN",None)
        # Refuse to test against a different already-running service.
        port=int(env.get("API_PORT","8000"))
        if rank==0:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",port))
        s.state["current"]="server"
        s.save()
        with (report/"server-console.log").open("w") as log:
            server=subprocess.Popen(["bash","scripts/serve.sh"],cwd=ROOT,env=env,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            if rank:
                s.state.update(status="PEER_SERVING",current="server")
                s.save()
                rc=server.wait(timeout=s.remaining())
                if rc!=0:
                    raise RuntimeError(f"headless server exited {rc}")
                s.state.update(status="PEER_EXITED",current=None)
                return
            # Readiness alone is not a successful qualification.
            url=f"http://127.0.0.1:{port}"
            startup=time.monotonic()+int(env.get("STARTUP_TIMEOUT","7200"))
            while not ready(url):
                if server.poll() is not None:
                    raise RuntimeError(f"server exited {server.returncode}; inspect serve.log")
                if time.monotonic()>=startup:
                    raise TimeoutError("server startup deadline")
                s.remaining()
                time.sleep(5)
            if server.poll() is not None:
                raise RuntimeError("server exited before API gate")
            if "ERGO_SM80_MARLIN_QDQ_GUARD_PASS" not in (report/"serve.log").read_text(errors="replace"):
                raise RuntimeError("missing post-load Marlin QDQ guard evidence")
            s.state["stages"].append({"name":"server_readiness","status":"PASS"})
            s.save()
            s.run("api",[PY,"scripts/qualify_api.py","--base",url,"--out",str(report/"api.json"),
                "--concurrencies",env.get("BENCH_CONCURRENCIES","1,4,8,16"),
                "--requests",env.get("BENCH_REQUESTS","16")])
            s.state.update(status="PASS_INITIAL_QUALIFICATION",current=None)
    except KeyboardInterrupt as e:
        s.state.update(status="PEER_STOPPED_BY_OPERATOR" if rank and s.state["status"]=="PEER_SERVING" else "INTERRUPTED",error=str(e))
        raise
    except BaseException as e:
        s.state.update(status="FAIL",error=repr(e))
        raise
    finally:
        s.close()
        stop_group(server)
        s.save()
        print(f"Final status: {report/'status.json'}: {s.state['status']}",flush=True)

if __name__=="__main__":
    main()
