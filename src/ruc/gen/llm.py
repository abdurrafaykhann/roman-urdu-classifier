"""LLM clients (Groq, Gemini) with delay between calls, backoff on 429, an on-disk cache and resume.

The pipeline only needs `complete(system, prompt) -> str`, so tests use a fake client and never touch the network.
Rate limits are config, not constants: free-tier numbers change.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol


class RateLimitExhausted(RuntimeError):
    """Raised when retries on 429 ran out (typically the daily quota). Resume later: the cache keeps finished work."""


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, prompt: str) -> str: ...


class Cache:
    """Append-only JSONL keyed by sha256(model, system, prompt, temperature)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rec = json.loads(line)
                        self._data[rec["k"]] = rec["v"]
                    except (json.JSONDecodeError, KeyError):
                        continue  # a half-written last line after a crash

    @staticmethod
    def key(model: str, system: str, prompt: str, extra: str = "") -> str:
        return hashlib.sha256("\x1f".join([model, system, prompt, extra]).encode()).hexdigest()

    def get(self, k: str) -> str | None:
        return self._data.get(k)

    def put(self, k: str, v: str) -> None:
        self._data[k] = v
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._data)


class CachedClient:
    """Wraps any client with the cache and a minimum delay between real calls."""

    def __init__(self, inner: LLMClient, cache: Cache, min_interval: float = 2.5, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic, temperature_tag: str = ""):
        self.inner, self.cache, self.min_interval = inner, cache, min_interval
        self.model = inner.model
        self._sleep, self._clock, self._last = sleep, clock, None
        self.tag = temperature_tag
        self.hits = self.calls = 0

    def complete(self, system: str, prompt: str) -> str:
        k = Cache.key(self.inner.model, system, prompt, self.tag)
        hit = self.cache.get(k)
        if hit is not None:
            self.hits += 1
            return hit
        if self._last is not None:
            wait = self.min_interval - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        out = self.inner.complete(system, prompt)
        self._last = self._clock()
        self.calls += 1
        self.cache.put(k, out)
        return out


def _post_with_backoff(post: Callable[[], tuple[int, dict, dict]], max_retries: int, sleep: Callable[[float], None]) -> dict:
    delay = 5.0
    for attempt in range(max_retries + 1):
        status, headers, body = post()
        if status == 200:
            return body
        if status in (429, 500, 502, 503, 504):
            if attempt == max_retries:
                raise RateLimitExhausted(f"HTTP {status} after {max_retries} retries")
            try:
                wait = float(headers.get("retry-after", delay))
            except ValueError:
                wait = delay
            sleep(min(max(wait, delay), 120))
            delay = min(delay * 2, 120)
            continue
        raise RuntimeError(f"HTTP {status}: {str(body)[:300]}")
    raise AssertionError("unreachable")


class GroqClient:
    """Groq's OpenAI-compatible chat endpoint. Key from GROQ_API_KEY, model from GROQ_MODEL."""

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str | None = None, api_key: str | None = None, temperature: float = 0.9, max_retries: int = 6,
                 json_mode: bool = False, sleep: Callable[[float], None] = time.sleep, timeout: float = 60, max_tokens: int = 3500):
        self.model = model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        self.temperature, self.max_retries, self.json_mode, self._sleep, self.timeout = temperature, max_retries, json_mode, sleep, timeout
        self.max_tokens = max_tokens

    def complete(self, system: str, prompt: str) -> str:
        import httpx

        payload = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                   **({"reasoning_effort": "low"} if "gpt-oss" in self.model else {}),
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}

        def post():
            try:
                r = httpx.post(self.URL, json=payload, headers={"Authorization": f"Bearer {self.api_key}"}, timeout=self.timeout)
            except httpx.TransportError:  # timeout, reset, DNS: retry like a 503
                return 503, {}, {}
            try:
                body = r.json()
            except ValueError:
                body = {"raw": r.text}
            return r.status_code, {k.lower(): v for k, v in r.headers.items()}, body

        body = _post_with_backoff(post, self.max_retries, self._sleep)
        return body["choices"][0]["message"]["content"]


class GeminiClient:
    """Gemini via the REST API. Key from GEMINI_API_KEY, model from GEMINI_MODEL."""

    def __init__(self, model: str | None = None, api_key: str | None = None, temperature: float = 0.9, max_retries: int = 6,
                 sleep: Callable[[float], None] = time.sleep, timeout: float = 90):
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.temperature, self.max_retries, self._sleep, self.timeout = temperature, max_retries, sleep, timeout

    def complete(self, system: str, prompt: str) -> str:
        import httpx

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                   "generationConfig": {"temperature": self.temperature}}

        def post():
            try:
                r = httpx.post(url, json=payload, headers={"x-goog-api-key": self.api_key}, timeout=self.timeout)
            except httpx.TransportError:  # timeout, reset, DNS: retry like a 503
                return 503, {}, {}
            try:
                body = r.json()
            except ValueError:
                body = {"raw": r.text}
            return r.status_code, {k.lower(): v for k, v in r.headers.items()}, body

        body = _post_with_backoff(post, self.max_retries, self._sleep)
        return body["candidates"][0]["content"]["parts"][0]["text"]
