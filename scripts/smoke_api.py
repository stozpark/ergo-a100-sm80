#!/usr/bin/env python3
"""OpenAI-compatible chat smoke and concurrency benchmark; standard library only."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import statistics
import sys
import time
import urllib.request


def request(base, path, payload=None, timeout=300):
    headers = {"Content-Type": "application/json"}
    if os.getenv("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    req = urllib.request.Request(base.rstrip("/") + path, headers=headers,
                                 data=json.dumps(payload).encode() if payload is not None else None)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def trial(base, model, i, tokens, timeout):
    payload = {"model": model, "messages": [{"role": "user", "content": f"Test {i}: What is 17 + 25? Respond with just the number."}],
               "temperature": 0, "max_tokens": tokens}
    start = time.monotonic()
    result = request(base, "/v1/chat/completions", payload, timeout)
    elapsed = time.monotonic() - start
    choice = result["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    count = result.get("usage", {}).get("completion_tokens", 0)
    # A response can be nonempty but still incorrect; record both conditions.
    return {"id": i, "latency_s": elapsed, "completion_tokens": count,
            "nonempty": bool(content.strip() or reasoning.strip()),
            "exact_answer": content.strip() == "42", "finish_reason": choice.get("finish_reason"),
            "content": content[:400], "reasoning_chars": len(reasoning)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="ergo")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--requests", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--out", default="reports/api-smoke.json")
    a = p.parse_args()
    if min(a.concurrency, a.requests, a.max_tokens, a.timeout) <= 0:
        p.error("positive values required")
    models = request(a.base, "/v1/models", timeout=a.timeout)
    if a.model not in {x["id"] for x in models.get("data", [])}:
        p.error("served model not found")
    results, failures = [], []
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        futures = {pool.submit(trial, a.base, a.model, i, a.max_tokens, a.timeout): i for i in range(a.requests)}
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as e:
                failures.append({"id": futures[future], "error": str(e)})
    wall = time.monotonic() - start
    report = {"concurrency": a.concurrency, "requests": a.requests, "wall_s": wall,
              "aggregate_completion_tokens_per_s": sum(r["completion_tokens"] for r in results) / wall,
              "median_e2e_s": statistics.median(r["latency_s"] for r in results) if results else None,
              "transport_failures": failures, "exact_answers": sum(r["exact_answer"] for r in results),
              "results": sorted(results, key=lambda r: r["id"])}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    # A transport smoke pass is not a correctness or throughput qualification.
    sys.exit(bool(failures or any(not r["nonempty"] or r["completion_tokens"] <= 0 for r in results)))


if __name__ == "__main__":
    main()
