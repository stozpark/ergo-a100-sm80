#!/usr/bin/env python3
"""Validate index and safetensors headers without materializing weights."""
import hashlib
import json
from pathlib import Path
import struct
from collections import defaultdict
from math import prod


DTYPE_BYTES = {"BOOL":1,"I8":1,"U8":1,"F8_E4M3":1,"F8_E4M3FN":1,
               "F8_E5M2":1,"F8_E8M0":1,"F8_E8M0FNU":1,
               "I16":2,"U16":2,"F16":2,"BF16":2,"F32":4,
               "I32":4,"U32":4,"F64":8,"I64":8,"U64":8,
               "F4":.5,"F4_E2M1":.5,"F4_E2M1FN":.5}


def parse_json(raw):
    def pairs(items):
        out = {}
        for k,v in items:
            if k in out:
                raise ValueError(f"duplicate JSON key {k}")
            out[k] = v
        return out
    return json.loads(raw, object_pairs_hook=pairs)


def read_header(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"truncated prefix: {path.name}")
        n = struct.unpack("<Q",prefix)[0]
        if not 2 <= n <= min(100_000_000,size-8):
            raise ValueError(f"invalid header length: {path.name}")
        raw = f.read(n)
    if len(raw) != n:
        raise ValueError(f"truncated header: {path.name}")
    data = parse_json(raw)
    tensors = {k:v for k,v in data.items() if k!="__metadata__"}
    if not tensors:
        raise ValueError(f"empty tensors: {path.name}")
    ranges = []
    for name, entry in tensors.items():
        shape, offsets = entry["shape"], entry["data_offsets"]
        if any(type(d) is not int or d<0 for d in shape) or len(offsets)!=2:
            raise ValueError(f"invalid tensor shape/offsets: {name}")
        lo, hi = offsets
        if type(lo) is not int or type(hi) is not int or not 0<=lo<=hi<=size-n-8:
            raise ValueError(f"truncated/invalid data: {name}")
        dtype = entry["dtype"]
        # Unknown future storage dtypes are rejected instead of guessing.
        if dtype not in DTYPE_BYTES:
            raise ValueError(f"unreviewed safetensors dtype {dtype}: {name}")
        if hi-lo != prod(shape)*DTYPE_BYTES[dtype]:
            raise ValueError(f"wrong tensor byte count: {name}")
        ranges.append((lo,hi))
    end=0
    for lo,hi in sorted(ranges):
        if lo!=end:
            raise ValueError(f"overlap/gap in {path.name}")
        end=hi
    if end!=size-n-8:
        raise ValueError(f"trailing/truncated tensor bytes: {path.name}")
    return tensors, raw, size, end


def inspect_snapshot(root, min_bytes=0, full_hash=False):
    root=Path(root)
    index=root/"model.safetensors.index.json"
    if not index.is_file():
        raise ValueError(f"missing {index.name}")
    manifest=index.read_bytes()
    data=parse_json(manifest)
    by_file=defaultdict(set)
    for name,file in data["weight_map"].items():
        if not isinstance(file,str) or Path(file).name!=file or not file.endswith(".safetensors"):
            raise ValueError("unexpected shard path")
        by_file[file].add(name)
    if not by_file:
        raise ValueError("empty index")
    fingerprint=hashlib.sha256()
    fingerprint.update(b"full-v1\0" if full_hash else b"headers-v1\0")
    # ErgoTokenizer accepts its serialized fast tokenizer or SentencePiece source.
    if not any((root/name).is_file() for name in ("tokenizer.json","tokenizer.model")):
        raise ValueError("missing tokenizer.json or tokenizer.model")
    for name in ("model.safetensors.index.json","config.json","tokenizer.json","tokenizer_config.json","tokenizer.model","generation_config.json","chat_template.jinja","special_tokens_map.json","added_tokens.json","vocab.json","merges.txt"):
        path=root/name
        if name in ("config.json","tokenizer_config.json") and not path.is_file():
            raise ValueError(f"missing {name}")
        if path.is_file():
            fingerprint.update(name.encode()+b"\0"+hashlib.sha256(path.read_bytes()).digest())
    bytes_total,payload_total=0,0
    dtype_counts=defaultdict(int)
    for file,names in sorted(by_file.items()):
        path=root/file
        if not path.is_file():
            raise ValueError(f"missing shard {file}")
        tensors,raw,size,payload=read_header(path)
        if set(tensors)!=names:
            raise ValueError(f"index/header names mismatch: {file}")
        bytes_total+=size
        payload_total+=payload
        fingerprint.update(file.encode()+b"\0"+str(size).encode()+b"\0"+hashlib.sha256(raw).digest())
        for entry in tensors.values():
            dtype_counts[entry["dtype"]]+=1
        if full_hash:
            with path.open("rb") as f:
                h=hashlib.sha256()
                for chunk in iter(lambda:f.read(8*1024*1024),b""):
                    h.update(chunk)
            fingerprint.update(h.digest())
    if bytes_total<min_bytes:
        raise ValueError(f"checkpoint unexpectedly small: {bytes_total}")
    indexed_total=data.get("metadata",{}).get("total_size")
    if indexed_total is not None and int(indexed_total)!=payload_total:
        raise ValueError("index metadata.total_size disagrees with shard payloads")
    return {"shards":len(by_file),"bytes":bytes_total,"payload_bytes":payload_total,
            "tensors":sum(len(n) for n in by_file.values()),"dtypes":dict(dtype_counts),
            "fingerprint":fingerprint.hexdigest(),"fingerprint_mode":"full" if full_hash else "headers"}
