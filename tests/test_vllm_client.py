"""Tests for the tiny OpenAI-compatible vLLM client.

Network is mocked via monkeypatching urllib.request.urlopen so we never
actually open a socket.
"""
from __future__ import annotations

import io
import json
from urllib import error as urlerror

import pytest

from src.serve import vllm_client


class _FakeResponse:
    def __init__(self, body: dict, status: int = 200):
        self._body = json.dumps(body).encode("utf-8")
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_complete_happy_path(monkeypatch):
    fake_payload = {
        "choices": [{"text": " hello world"}],
        "usage": {
            "prompt_tokens": 4,
            "completion_tokens": 2,
            "total_tokens": 6,
        },
    }

    def fake_urlopen(req, timeout=60.0):
        # the request body should be the right shape
        body = json.loads(req.data.decode("utf-8"))
        assert body["model"] == "qwen2-7b-gptq"
        assert body["max_tokens"] == 16
        return _FakeResponse(fake_payload)

    monkeypatch.setattr(vllm_client.request, "urlopen", fake_urlopen)

    res = vllm_client.complete(
        "http://localhost:8000",
        model="qwen2-7b-gptq",
        prompt="Hi",
        max_tokens=16,
    )
    assert res.text == " hello world"
    assert res.prompt_tokens == 4
    assert res.completion_tokens == 2
    assert res.total_tokens == 6
    assert res.elapsed_sec >= 0.0


def test_complete_strips_trailing_slash(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=60.0):
        seen["url"] = req.full_url
        return _FakeResponse({"choices": [{"text": ""}], "usage": {}})

    monkeypatch.setattr(vllm_client.request, "urlopen", fake_urlopen)
    vllm_client.complete("http://localhost:8000/", "m", "p")
    # no double slash before /v1
    assert seen["url"] == "http://localhost:8000/v1/completions"


def test_complete_http_error(monkeypatch):
    def fake_urlopen(req, timeout=60.0):
        raise urlerror.HTTPError(
            url=req.full_url,
            code=503,
            msg="overloaded",
            hdrs=None,
            fp=io.BytesIO(b"server busy"),
        )

    monkeypatch.setattr(vllm_client.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="vllm HTTP 503"):
        vllm_client.complete("http://x", "m", "p")


def test_health_ok(monkeypatch):
    def fake_urlopen(url, timeout=5.0):
        return _FakeResponse({}, status=200)

    monkeypatch.setattr(vllm_client.request, "urlopen", fake_urlopen)
    assert vllm_client.health("http://localhost:8000") is True


def test_health_unreachable(monkeypatch):
    def fake_urlopen(url, timeout=5.0):
        raise urlerror.URLError("conn refused")

    monkeypatch.setattr(vllm_client.request, "urlopen", fake_urlopen)
    assert vllm_client.health("http://localhost:8000") is False


def test_health_timeout(monkeypatch):
    def fake_urlopen(url, timeout=5.0):
        raise TimeoutError("slow")

    monkeypatch.setattr(vllm_client.request, "urlopen", fake_urlopen)
    assert vllm_client.health("http://localhost:8000") is False
