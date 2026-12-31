"""Language-model access behind one small interface, so the provider can be swapped or run locally."""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Protocol

from .errors import LLMError


class LLMClient(Protocol):
    def complete_json(self, *, system: str, user: str, schema: dict, name: str) -> dict: ...


class AnthropicClient:
    """Calls the Anthropic Messages API and forces a structured result through a tool schema.

    Not exercised against the live API in this repository's tests (no key in CI); verify with a real key
    before relying on it, and check the model name against current documentation."""

    DEFAULT_MODEL = "claude-sonnet-5-6"

    def __init__(self, model: str | None = None, api_key: str | None = None, max_tokens: int = 1500,
                 timeout: float = 30.0):
        self.model = model or os.environ.get("INTENTCORE_MODEL", self.DEFAULT_MODEL)
        self.max_tokens, self.timeout, self._api_key = max_tokens, timeout, api_key
        self._client = None

    def _get(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise LLMError("install the 'anthropic' package to use AnthropicClient") from exc
            self._client = anthropic.Anthropic(api_key=self._api_key, timeout=self.timeout, max_retries=2)
        return self._client

    def complete_json(self, *, system: str, user: str, schema: dict, name: str) -> dict:
        try:
            resp = self._get().messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": user}],
                tools=[{"name": name, "description": "Return the structured plan.", "input_schema": schema}],
                tool_choice={"type": "tool", "name": name})
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"model call failed: {type(exc).__name__}") from exc
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == name:
                return dict(block.input)
        raise LLMError("model returned no structured output")


def _extract_json(text: str) -> dict:
    """Parse a model reply as a JSON object, tolerating thinking blocks and surrounding text."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    try:
        obj = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("model did not return JSON") from None
        try:
            obj = json.loads(text[start:end + 1])
        except ValueError as exc:
            raise LLMError("model returned invalid JSON") from exc
    if not isinstance(obj, dict):
        raise LLMError("model JSON is not an object")
    return obj


class OllamaClient:
    """Runs an open model locally through Ollama (free; nothing leaves your machine).

    Uses the /api/chat endpoint with a JSON schema in ``format``, which makes Ollama constrain the output.
    Ollama's cloud models do not support structured outputs, so use a local model. Quality depends on the model you
    pull: measure it with ``intentcore evaluate`` before trusting it."""

    DEFAULT_MODEL = "qwen3:8b"

    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 180.0,
                 temperature: float = 0.2):
        self.model = model or os.environ.get("INTENTCORE_OLLAMA_MODEL", self.DEFAULT_MODEL)
        host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.host = (host if "://" in host else f"http://{host}").rstrip("/")
        self.timeout, self.temperature = timeout, temperature

    def complete_json(self, *, system: str, user: str, schema: dict, name: str) -> dict:
        body = {"model": self.model, "stream": False, "format": schema,
                "options": {"temperature": self.temperature},
                "messages": [{"role": "system",
                              "content": system + "\n\nReturn only JSON that matches this schema:\n" + json.dumps(schema)},
                             {"role": "user", "content": user}]}
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            hint = f" Pull it first with: ollama pull {self.model}" if exc.code == 404 else ""
            raise LLMError(f"Ollama returned HTTP {exc.code}.{hint}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise LLMError(f"cannot reach Ollama at {self.host}. Is it running?") from exc
        except ValueError as exc:
            raise LLMError("Ollama returned an unreadable response") from exc
        content = (payload.get("message") or {}).get("content", "")
        if not content:
            raise LLMError("Ollama returned an empty reply")
        return _extract_json(content)


class FakeClient:
    """Scripted client for tests: each call returns (or raises) the next item."""

    def __init__(self, responses: list[Any]):
        self.responses, self.calls = list(responses), []

    def complete_json(self, *, system: str, user: str, schema: dict, name: str) -> dict:
        self.calls.append({"system": system, "user": user, "name": name})
        if not self.responses:
            raise LLMError("no scripted response left")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item() if callable(item) else item
