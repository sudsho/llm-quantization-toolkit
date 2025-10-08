"""Tiny OpenAI-compatible client for the local vLLM server.

We do not use the openai SDK directly to keep the dep set small. The vLLM
server speaks the OpenAI completions / chat completions protocol on
http://host:port/v1/.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any
from urllib import error, request


@dataclass
class CompletionResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    elapsed_sec: float


def _post_json(url: str, body: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as e:
        raise RuntimeError(f"vllm HTTP {e.code}: {e.read().decode('utf-8', 'ignore')}")
    payload["_elapsed_sec"] = time.perf_counter() - t0
    return payload


def complete(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    n: int = 1,
) -> CompletionResult:
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "n": n,
    }
    payload = _post_json(f"{base_url.rstrip('/')}/v1/completions", body)
    text = payload["choices"][0]["text"]
    usage = payload.get("usage", {})
    return CompletionResult(
        text=text,
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        total_tokens=int(usage.get("total_tokens", 0)),
        elapsed_sec=float(payload["_elapsed_sec"]),
    )


def health(base_url: str, timeout: float = 5.0) -> bool:
    try:
        with request.urlopen(f"{base_url.rstrip('/')}/health", timeout=timeout) as r:
            return r.status == 200
    except (error.URLError, TimeoutError):
        return False
