#!/usr/bin/env python3
"""Local endpoint correctness, tool-call and streaming throughput checks."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import statistics
import time
import urllib.request


def request(base, path, body=None, timeout=600):
    headers = {"Content-Type": "application/json"}
    if os.getenv("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    req = urllib.request.Request(base.rstrip("/") + path,
        data=None if body is None else json.dumps(body).encode(), headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def call(base, path, body=None, timeout=600):
    with request(base, path, body, timeout) as r:
        return json.load(r)


def ready(base, model="ergo"):
    try:
        return model in {m["id"] for m in call(base, "/v1/models", timeout=5).get("data", [])}
    except (OSError, ValueError, KeyError):
        return False


def chat(base, model, messages, **extra):
    payload = dict(model=model, messages=messages, temperature=0, max_tokens=4096)
    payload.update(extra)
    return call(base, "/v1/chat/completions", payload)


def answer(result):
    choice = result["choices"][0]
    return choice["message"], choice.get("finish_reason")


def require_exact(result, want):
    msg, finish = answer(result)
    got = (msg.get("content") or "").strip()
    if got != want or finish != "stop":
        raise AssertionError(f"expected {want!r}; got {got[:200]!r}, finish={finish!r}")
    return {"answer": got, "reasoning_present": bool(msg.get("reasoning") or msg.get("reasoning_content"))}


def tool_gate(base, model):
    messages = [{"role":"user","content":"Use lookup_test to look up the code for alpha. Do not invent the code."}]
    tools = [{"type":"function","function":{"name":"lookup_test",
              "description":"Return a test code for a key.",
              "parameters":{"type":"object","properties":{"key":{"type":"string"}},
                            "required":["key"],"additionalProperties":False}}}]
    # Auto choice exercises the model's actual parser; no arbitrary tool execution.
    r = chat(base, model, messages, tools=tools, tool_choice="auto")
    msg, finish = answer(r)
    calls = msg.get("tool_calls") or []
    if len(calls) != 1 or finish != "tool_calls":
        raise AssertionError(f"expected one tool call; got {len(calls)} finish={finish!r}")
    tc = calls[0]
    if tc["function"]["name"] != "lookup_test" or json.loads(tc["function"]["arguments"]) != {"key":"alpha"}:
        raise AssertionError("incorrect tool arguments")
    assistant = {"role":"assistant","content":msg.get("content"),"tool_calls":calls}
    reasoning = msg.get("reasoning") or msg.get("reasoning_content")
    if reasoning:
        assistant["reasoning"] = reasoning
    messages += [assistant, {"role":"tool","tool_call_id":tc["id"],"content":"TEST-7419"},
                 {"role":"user","content":"Return exactly the lookup result without explanation."}]
    r = chat(base, model, messages, tools=tools, tool_choice="none")
    return require_exact(r, "TEST-7419")


def consume_stream(lines, started, clock=time.monotonic):
    first = first_answer = last = usage = finish = None
    done = False
    chunks = 0
    for raw in lines:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            break
        ev = json.loads(payload)
        if ev.get("error"):
            raise RuntimeError(str(ev["error"]))
        if ev.get("usage") is not None:
            usage = ev["usage"]
        for choice in ev.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                now = clock()
                if first is None:
                    first = now
                last = now
                chunks += 1
                if delta.get("content") and first_answer is None:
                    first_answer = now
    if not done or first is None or first_answer is None or usage is None or usage.get("completion_tokens",0)<=0:
        raise RuntimeError("incomplete stream, no answer, or missing token usage")
    if finish not in ("stop","length"):
        raise RuntimeError(f"unexpected finish reason {finish!r}")
    count = usage["completion_tokens"]
    return {"completion_tokens": count, "prompt_tokens": usage.get("prompt_tokens"),
            "ttft_s": first-started, "first_answer_s": first_answer-started,
            "elapsed_s": clock()-started, "decode_s_per_token_estimate":
                (last-first)/(count-1) if count>1 else None,
            "visible_chunks":chunks,"finish_reason":finish}


def stream_one(base, model, job):
    payload = {"model":model,"messages":[{"role":"user","content":
        f"Request {job}. Explain binary search in Python in at most 120 words."}],
        "temperature":0,"max_tokens":2048,"stream":True,
        "stream_options":{"include_usage":True}}
    start = time.monotonic()
    with request(base, "/v1/chat/completions", payload) as r:
        result = consume_stream(r, start)
    return {"job":job, **result}


def benchmark(base, model, concurrency, requests):
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda i:stream_one(base,model,i),range(requests)))
    elapsed = time.monotonic()-start
    tpot = [r["decode_s_per_token_estimate"] for r in results if r["decode_s_per_token_estimate"] is not None]
    return {"concurrency":concurrency,"requests":requests,"elapsed_s":elapsed,
            "aggregate_completion_tok_s":sum(r["completion_tokens"] for r in results)/elapsed,
            "median_ttft_s":statistics.median(r["ttft_s"] for r in results),
            "median_estimated_tpot_s":statistics.median(tpot) if tpot else None,
            "length_limited":sum(r["finish_reason"]=="length" for r in results),
            "requests_detail":results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",default="http://127.0.0.1:8000")
    p.add_argument("--model",default="ergo")
    p.add_argument("--out",default="reports/api.json")
    p.add_argument("--concurrencies",default="1,4,8,16")
    p.add_argument("--requests",type=int,default=16)
    a = p.parse_args()
    conc = [int(x) for x in a.concurrencies.split(",")]
    if not conc or min(conc)<1 or a.requests<max(conc):
        p.error("positive concurrency <= request count required")
    out = Path(a.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    result = {"status":"RUNNING","gates":{},"benchmarks":[]}
    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2)+"\n")
        tmp.replace(out)
    save()
    try:
        if not ready(a.base,a.model):
            raise RuntimeError("model unavailable")
        result["gates"]["arithmetic"] = require_exact(chat(a.base,a.model,[
            {"role":"user","content":"What is 17+25? Reply only with the integer."}]),"42")
        save()
        result["gates"]["tool_roundtrip"] = tool_gate(a.base,a.model)
        save()
        for c in conc:
            result["benchmarks"].append(benchmark(a.base,a.model,c,a.requests))
            save()
        result["status"] = "PASS"
    except BaseException as e:
        result["status"] = "FAIL"
        result["error"] = repr(e)
        raise
    finally:
        save()

if __name__ == "__main__":
    main()
