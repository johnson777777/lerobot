"""The code-writing model behind one interface: `complete(messages) -> str`.

Messages use the OpenAI chat format (role + content; content may be a list of
{"type": "text"} / {"type": "image_url"} parts), which OpenRouter accepts for every model.

- `ScriptedLlm`: replies from a list (tests, offline runs). Never touches the network.
- `OpenRouterLlm`: https://openrouter.ai chat completions with the standard library only (no new
  dependency). Every call costs money: only built when `cap.llm.provider: openrouter`.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml


class LlmError(Exception):
    pass


class LlmClient(Protocol):
    name: str

    def complete(self, messages: list[dict[str, Any]]) -> str: ...


class ScriptedLlm:
    """Returns `replies` in order (a reply may be a callable taking the messages). After the last
    one: FINISH."""

    name = "scripted"

    def __init__(self, replies: Sequence[str | Callable[[list[dict[str, Any]]], str]]) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict[str, Any]]] = []

    @classmethod
    def from_yaml(cls, path: Path) -> ScriptedLlm:
        data = yaml.safe_load(Path(path).read_text())
        replies = data.get("replies") if isinstance(data, dict) else data
        if not isinstance(replies, list) or not all(isinstance(r, str) for r in replies):
            raise ValueError(f"{path}: expected a list of reply strings (or {{replies: [...]}})")
        return cls(replies)

    def complete(self, messages: list[dict[str, Any]]) -> str:
        self.calls.append(messages)
        if not self.replies:
            return "FINISH"
        r = self.replies.pop(0)
        return r(messages) if callable(r) else r


class OpenRouterLlm:
    def __init__(self, model: str, api_key: str, base_url: str = "https://openrouter.ai/api/v1",
                 temperature: float = 0.2, max_tokens: int = 2000, timeout_s: float = 90.0) -> None:
        self.name = f"openrouter:{model}"
        self.model, self._key, self.base_url = model, api_key, base_url.rstrip("/")
        self.temperature, self.max_tokens, self.timeout_s = temperature, max_tokens, timeout_s
        self.usage: list[dict[str, Any]] = []   # token counts and cost per call, as reported by the API

    @property
    def total_cost(self) -> float:
        """US$ spent by this client so far (OpenRouter's `usage.cost`; logs / dashboard only, never the prompt)."""
        return round(sum(float(u.get("cost") or 0.0) for u in self.usage), 6)

    def complete(self, messages: list[dict[str, Any]]) -> str:
        body = json.dumps({"model": self.model, "messages": messages, "temperature": self.temperature,
                           "max_tokens": self.max_tokens}).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, method="POST", headers={
            "Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
            "X-Title": "lekiwi-cap"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 - fixed https URL
                data = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            raise LlmError(f"OpenRouter HTTP {exc.code}: {exc.read()[:300]!r}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LlmError(f"OpenRouter unreachable: {exc}") from exc
        if "error" in data:
            raise LlmError(f"OpenRouter error: {data['error']}")
        self.usage.append(data.get("usage") or {})
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmError(f"unexpected OpenRouter response: {str(data)[:300]}") from exc


def build_llm(cfg: Any, root: Path) -> LlmClient:
    """From `cap.llm` (core.config.CapLlmConfig)."""
    if cfg.provider == "fake":
        if cfg.fake_replies is None:
            return ScriptedLlm([])
        path = cfg.fake_replies if Path(cfg.fake_replies).is_absolute() else root / cfg.fake_replies
        return ScriptedLlm.from_yaml(path)
    if not cfg.model:
        raise LlmError("cap.llm.model is not set (an OpenRouter model id, in configs/local.yaml)")
    key = os.environ.get(cfg.api_key_env, "").strip()
    if not key and cfg.api_key_file:
        path = cfg.api_key_file if Path(cfg.api_key_file).is_absolute() else root / cfg.api_key_file
        key = path.read_text().strip() if path.exists() else ""
    if not key:
        raise LlmError(f"no OpenRouter key: set ${cfg.api_key_env} or cap.llm.api_key_file")
    return OpenRouterLlm(cfg.model, key, cfg.base_url, cfg.temperature, cfg.max_tokens, cfg.timeout_s)


@dataclass(frozen=True)
class Reply:
    decision: str            # "continue" | "finish" | "invalid"
    code: str | None
    text: str
    problem: str | None = None


_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_KEYWORD = re.compile(r"^[ \t>*_#]*(CONTINUE|FINISH)\b", re.MULTILINE)


def parse_reply(text: str) -> Reply:
    """`CONTINUE` + one ```python block, or `FINISH` (case-sensitive keywords, as CaP-X's
    REGENERATE / FINISH). Text before the keyword (reasoning) is allowed."""
    text = text or ""
    full = text
    cut = text.rfind("</think>")       # some models leak their reasoning (with draft code) before this tag
    if cut >= 0:
        text = text[cut + len("</think>"):]
    k = _KEYWORD.search(text)          # first keyword at the start of a line, outside code
    m = _FENCE.search(text, k.end() if k else 0)
    if k is not None and (m is None or k.start() < m.start()):
        if k.group(1) == "FINISH":
            return Reply("finish", None, full)
        if m is None:
            return Reply("invalid", None, full, "CONTINUE without a ```python code block")
        return Reply("continue", m.group(1).strip("\n"), full)
    if m is not None:
        # code without the keyword: models often drop it; run the code (the prompt still asks for CONTINUE)
        return Reply("continue", m.group(1).strip("\n"), full, "CONTINUE keyword missing (code run anyway)")
    return Reply("invalid", None, full, "reply has neither CONTINUE + code nor FINISH")
