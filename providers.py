"""LLM and simulated runners for polycracker-dyno benchmark turns."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import ssl
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

ProviderName = Literal["anthropic", "openai", "gemini"]

DEFAULT_MODELS: dict[ProviderName, str] = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-6.2-sol",
    "gemini": "gemini-4-hydrogen",
}

# USD per 1M tokens — December 2026 published list pricing + cache multipliers (longest-prefix match).
@dataclass(frozen=True)
class ModelRateCard:
    input_mtok: float
    output_mtok: float
    cache_read_mult: float
    cache_write_mult: float = 1.25
    tier_prompt_tokens: int | None = None
    tier_input_mtok: float | None = None
    tier_output_mtok: float | None = None
    long_context_prompt_tokens: int | None = None
    long_input_rate_mult: float = 1.0
    long_output_rate_mult: float = 1.0


_GPT6_LONG = dict(long_context_prompt_tokens=272_000, long_input_rate_mult=2.0, long_output_rate_mult=1.5)

MODEL_RATE_BY_PREFIX: dict[str, ModelRateCard] = {
    # --- Anthropic ---
    "claude-fable-5-2": ModelRateCard(8.0, 40.0, 0.025, 1.25),
    "claude-mythos-5-2": ModelRateCard(8.0, 40.0, 0.025, 1.25),
    "claude-fable-5-1": ModelRateCard(10.0, 50.0, 0.025, 1.25),
    "claude-mythos-5-1": ModelRateCard(10.0, 50.0, 0.025, 1.25),
    "claude-opus-5-5": ModelRateCard(4.0, 20.0, 0.05, 1.25),
    "claude-sonnet-5-5": ModelRateCard(2.0, 10.0, 0.05, 1.25),
    "claude-haiku-5-5": ModelRateCard(
        0.10,
        0.50,
        0.10,
        1.25,
        tier_prompt_tokens=100_000,
        tier_input_mtok=0.50,
        tier_output_mtok=2.50,
    ),
    "claude-sonnet-5": ModelRateCard(2.0, 10.0, 0.10, 1.25),
    "claude-opus-5": ModelRateCard(5.0, 25.0, 0.10, 1.25),
    "claude-opus-4-8": ModelRateCard(5.0, 25.0, 0.10, 1.25),
    "claude-opus-4-7": ModelRateCard(5.0, 25.0, 0.10, 1.25),
    "claude-opus-4-6": ModelRateCard(5.0, 25.0, 0.10, 1.25),
    "claude-opus-4-5": ModelRateCard(5.0, 25.0, 0.10, 1.25),
    "claude-sonnet-4-6": ModelRateCard(3.0, 15.0, 0.10, 1.25),
    "claude-sonnet-4-5": ModelRateCard(3.0, 15.0, 0.10, 1.25),
    "claude-haiku-4-5": ModelRateCard(1.0, 5.0, 0.10, 1.25),
    "claude-haiku-4-6": ModelRateCard(1.0, 5.0, 0.10, 1.25),
    "claude-3-5-sonnet-latest": ModelRateCard(3.0, 15.0, 0.10, 1.25),
    # --- OpenAI (gpt-6* long-context cliff on totals > 272k prompt tokens) ---
    "gpt-6.3-astra": ModelRateCard(8.0, 40.0, 0.05, 1.25, **_GPT6_LONG),
    "gpt-6.2-astra": ModelRateCard(8.0, 40.0, 0.05, 1.25, **_GPT6_LONG),
    "gpt-6.2-sol": ModelRateCard(2.0, 10.0, 0.05, 1.25, **_GPT6_LONG),
    "gpt-6.1-sol": ModelRateCard(2.0, 10.0, 0.05, 1.25, **_GPT6_LONG),
    "gpt-6.1-terra": ModelRateCard(1.0, 5.0, 0.05, 1.25, **_GPT6_LONG),
    "gpt-6-luna": ModelRateCard(0.10, 0.50, 0.10, 1.25, **_GPT6_LONG),
    "gpt-6-astra": ModelRateCard(10.0, 50.0, 0.10, 1.25, **_GPT6_LONG),
    "gpt-5.3-codex": ModelRateCard(1.75, 14.0, 0.10, 1.25),
    "gpt-6": ModelRateCard(5.0, 20.0, 0.50, 1.0, **_GPT6_LONG),
    "gpt-5": ModelRateCard(4.0, 16.0, 0.50, 1.0),
    "gpt-4.1-mini": ModelRateCard(0.4, 1.6, 0.50, 1.0),
    "gpt-4.1": ModelRateCard(2.0, 8.0, 0.50, 1.0),
    "gpt-4o-mini": ModelRateCard(0.15, 0.6, 0.50, 1.0),
    "gpt-4o": ModelRateCard(2.5, 10.0, 0.50, 1.0),
    "o4-mini": ModelRateCard(4.0, 16.0, 0.25, 1.0),
    "o4": ModelRateCard(12.0, 48.0, 0.25, 1.0),
    "o3-mini": ModelRateCard(3.0, 12.0, 0.25, 1.0),
    "o3": ModelRateCard(10.0, 40.0, 0.10, 1.0),
    "o1-mini": ModelRateCard(3.0, 12.0, 0.10, 1.0),
    "o1": ModelRateCard(15.0, 60.0, 0.10, 1.0),
    # --- Google Gemini (cache-write billing begins 2027-01-12; read multipliers only through 2026) ---
    "gemini-4-carbon": ModelRateCard(4.0, 20.0, 0.05, 0.0),
    "gemini-4-argon": ModelRateCard(4.0, 20.0, 0.05, 0.0),
    "gemini-4-neon": ModelRateCard(3.0, 15.0, 0.05, 0.0),
    "gemini-4-hydrogen": ModelRateCard(1.5, 7.50, 0.05, 0.0),
    # gemini-3.8/3.6-flash: scheduled to rise to 1.50/7.50 on 2027-01-01 (Dec 2026 rates below).
    "gemini-3.8-flash": ModelRateCard(0.75, 3.75, 0.10, 0.0),
    "gemini-3.6-flash": ModelRateCard(0.75, 3.75, 0.10, 0.0),
    "gemini-3.5-flash-lite": ModelRateCard(0.30, 2.50, 0.10, 0.0),
    "gemini-3.1-pro": ModelRateCard(
        2.0,
        12.0,
        0.10,
        0.0,
        tier_prompt_tokens=200_000,
        tier_input_mtok=4.0,
        tier_output_mtok=18.0,
    ),
    "gemini-3-flash": ModelRateCard(0.50, 3.00, 0.10, 0.0),
    "gemini-2.5-pro": ModelRateCard(
        1.25,
        10.0,
        0.10,
        0.0,
        tier_prompt_tokens=200_000,
        tier_input_mtok=2.50,
        tier_output_mtok=15.0,
    ),
    "gemini-2.5-flash-lite": ModelRateCard(0.10, 0.40, 0.10, 0.0),
    "gemini-2.5-flash": ModelRateCard(0.30, 2.50, 0.10, 0.0),
    "gemini-2.0-flash": ModelRateCard(0.10, 0.40, 0.10, 0.0),
    "gemini-1.5-pro": ModelRateCard(1.25, 5.0, 0.10, 0.0),
    "gemini-1.5-flash": ModelRateCard(0.075, 0.30, 0.10, 0.0),
}

_PROVIDER_DEFAULT_RATE: dict[ProviderName, ModelRateCard] = {
    "anthropic": ModelRateCard(3.0, 15.0, 0.10, 1.25),
    "openai": ModelRateCard(2.0, 8.0, 0.50, 1.0),
    # Gemini cache-write billing begins 2027-01-12; read-only cache discount through Dec 2026.
    "gemini": ModelRateCard(0.10, 0.40, 0.10, 0.0),
}
HTTP_TIMEOUT_SEC = 120
ANTHROPIC_VERSION = "2023-06-01"


class ProviderHTTPError(RuntimeError):
    """Non-success HTTP response from a live provider."""

    def __init__(self, message: str, *, status_code: int | None = None, detail: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float = HTTP_TIMEOUT_SEC,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    context = ssl.create_default_context()
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise ProviderHTTPError(
            f"HTTP {exc.code} from {url}: {detail or exc.reason}",
            status_code=exc.code,
            detail=detail,
        ) from exc
    except urllib.error.URLError as exc:
        raise ProviderHTTPError(f"Request to {url} failed: {exc.reason}") from exc
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ProviderHTTPError(f"Expected JSON object from {url}")
    return data


def _normalize_model_id(model: str) -> str:
    lowered = model.strip().lower()
    if "/" in lowered:
        lowered = lowered.rsplit("/", 1)[-1]
    return lowered


def resolve_model_rate_card(model: str, provider: ProviderName) -> ModelRateCard:
    normalized = _normalize_model_id(model)
    exact = MODEL_RATE_BY_PREFIX.get(normalized)
    if exact is not None:
        return exact
    best_key = ""
    for key in MODEL_RATE_BY_PREFIX:
        if normalized.startswith(key) and len(key) > len(best_key):
            best_key = key
    if best_key:
        return MODEL_RATE_BY_PREFIX[best_key]
    return _PROVIDER_DEFAULT_RATE[provider]


def effective_model_rates(
    model: str,
    provider: ProviderName,
    total_prompt_tokens: int,
) -> tuple[float, float, float, float]:
    """Return (input $/MTok, output $/MTok, cache_read_mult, cache_write_mult) after tier/long-context cliffs."""
    card = resolve_model_rate_card(model, provider)
    in_rate = card.input_mtok
    out_rate = card.output_mtok
    if card.tier_prompt_tokens is not None and total_prompt_tokens > card.tier_prompt_tokens:
        if card.tier_input_mtok is not None:
            in_rate = card.tier_input_mtok
        if card.tier_output_mtok is not None:
            out_rate = card.tier_output_mtok
    cache_read = card.cache_read_mult
    cache_write = card.cache_write_mult
    if card.long_context_prompt_tokens is not None and total_prompt_tokens > card.long_context_prompt_tokens:
        in_rate *= card.long_input_rate_mult
        out_rate *= card.long_output_rate_mult
        cache_read *= card.long_input_rate_mult
        cache_write *= card.long_input_rate_mult
    return in_rate, out_rate, cache_read, cache_write


def compute_turn_cost_usd(
    model: str,
    provider: ProviderName,
    *,
    uncached_input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_creation_tokens: int = 0,
    total_prompt_tokens: int | None = None,
) -> float:
    uncached = max(0, int(uncached_input_tokens))
    cached_read = max(0, int(cached_input_tokens))
    cache_write = max(0, int(cache_creation_tokens))
    out_tok = max(0, int(output_tokens))
    total_prompt = total_prompt_tokens
    if total_prompt is None:
        total_prompt = uncached + cached_read + cache_write
    in_rate, out_rate, cache_read_mult, cache_write_mult = effective_model_rates(
        model,
        provider,
        total_prompt,
    )
    if provider == "gemini":
        cache_write = 0
        cache_write_mult = 0.0
    return (
        (uncached / 1_000_000) * in_rate
        + (cached_read / 1_000_000) * in_rate * cache_read_mult
        + (cache_write / 1_000_000) * in_rate * cache_write_mult
        + (out_tok / 1_000_000) * out_rate
    )


def _pricing_for_model(model: str, provider: ProviderName) -> tuple[float, float]:
    card = resolve_model_rate_card(model, provider)
    return card.input_mtok, card.output_mtok


def _is_official_openai_base(base_url: str | None) -> bool:
    if not base_url:
        return True
    lowered = base_url.lower()
    return "api.openai.com" in lowered


def _openai_uses_max_completion_tokens(model: str, base_url: str | None = None) -> bool:
    normalized = _normalize_model_id(model)
    if "reasoning" in normalized:
        return True
    if any(normalized.startswith(prefix) for prefix in ("o1", "o3", "o4", "o5", "gpt-5", "gpt-6")):
        return True
    if normalized.startswith("gpt-4.1") or normalized.startswith("gpt-4o"):
        return True
    if _is_official_openai_base(base_url):
        if normalized.startswith("gpt-3.5") or normalized.startswith("gpt-4-"):
            return False
        return True
    return any(normalized.startswith(prefix) for prefix in ("o1", "o3", "o4", "gpt-5", "gpt-6"))


def _openai_chat_completions_url(base_url: str | None) -> str:
    root = (base_url or "https://api.openai.com/v1").rstrip("/")
    if root.lower().endswith("/chat/completions"):
        return root
    return f"{root}/chat/completions"


def _anthropic_messages_url(base_url: str | None) -> str:
    root = (base_url or "https://api.anthropic.com").rstrip("/")
    lowered = root.lower()
    if lowered.endswith("/v1/messages"):
        return root
    if lowered.endswith("/v1"):
        return f"{root}/messages"
    return f"{root}/v1/messages"


def resolve_anthropic_base_url(
    provider: ProviderName,
    base_url: str | None,
    anthropic_base_url: str | None,
) -> str | None:
    """Explicit Anthropic URL wins; else env; else shared --base-url when provider is anthropic."""
    if anthropic_base_url:
        return anthropic_base_url
    env = os.environ.get("ANTHROPIC_BASE_URL")
    if env:
        return env
    if provider == "anthropic" and base_url:
        return base_url
    return None


def _gemini_api_root(base_url: str | None) -> str:
    return (
        (base_url or os.environ.get("GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com")
        .rstrip("/")
    )


def _gemini_generate_content_url(base_url: str | None, model: str) -> str:
    root = _gemini_api_root(base_url)
    model_id = model.strip()
    if model_id.startswith("models/"):
        resource = model_id
    else:
        resource = f"models/{model_id}"
    if resource.endswith(":generateContent"):
        return f"{root}/v1beta/{resource}"
    return f"{root}/v1beta/{resource}:generateContent"


def _openai_extract_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
                elif "text" in block:
                    parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def _openai_token_param_conflict(detail: str, used_key: str) -> str | None:
    lowered = detail.lower()
    if used_key == "max_tokens" and "max_completion_tokens" in lowered:
        return "max_completion_tokens"
    if used_key == "max_completion_tokens" and "max_tokens" in lowered and "max_completion_tokens" not in lowered:
        return "max_tokens"
    if "unsupported_parameter" in lowered or "unknown parameter" in lowered:
        if used_key == "max_tokens":
            return "max_completion_tokens"
        if used_key == "max_completion_tokens":
            return "max_tokens"
    return None


def is_retryable_provider_error(exc: BaseException) -> bool:
    if isinstance(exc, ProviderHTTPError):
        code = exc.status_code
        if code is None:
            return False
        if code in (408, 409, 429):
            return True
        if code >= 500:
            return True
        return False
    if isinstance(exc, urllib.error.URLError):
        return True
    return False


def is_fatal_provider_error(exc: BaseException) -> bool:
    if isinstance(exc, ProviderHTTPError):
        code = exc.status_code
        return code in (400, 401, 403, 404) if code is not None else False
    return False


ToolProtocol = Literal["native", "json-block"]


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None
    raw_arguments: str | None = None
    parse_error: str | None = None


class TurnCompletion(BaseModel):
    assistant_text: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    uncached_input_tokens: int = 0
    schema_churn_event: bool = False
    schema_churn_delta_tools: int = 0
    schema_churn_manifest_chars: int = 0
    turn_cost_usd: float
    cumulative_cost_usd: float
    tool_calls: list[ToolCall] = Field(default_factory=list)
    raw_assistant_message: dict[str, Any] | None = None


def _is_python_callable_spec(spec: str) -> bool:
    if ":" not in spec or any(ch.isspace() for ch in spec):
        return False
    mod_name, _, attr_name = spec.partition(":")
    if not mod_name or not attr_name:
        return False
    return all(part.isidentifier() for part in mod_name.split(".")) and attr_name.isidentifier()


def _serialized_char_len(payload: Any) -> int:
    if isinstance(payload, str):
        return len(payload)
    return len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))


class PayloadTransformer:
    """Optional stock-vs-trimmed payload transform hook for both SQL and MCP tracks.

    Accepts either:
    - Python callable spec: ``pkg.module:transform_fn``
    - Shell/subprocess command: e.g. ``python trim_hook.py`` (reads JSON envelope on stdin,
      writes transformed JSON envelope or transformed payload JSON to stdout).
    """

    def __init__(self, spec: str) -> None:
        self.spec = spec.strip()
        self._callable: Callable[[dict[str, Any]], Any] | None = None
        if _is_python_callable_spec(self.spec):
            mod_name, _, attr_name = self.spec.partition(":")
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr_name, None)
            if not callable(fn):
                raise RuntimeError(f"Payload transform '{self.spec}' is not callable.")
            self._callable = fn
        self.calls: int = 0
        self.raw_chars: int = 0
        self.transformed_chars: int = 0

    def transform(
        self,
        payload: Any,
        *,
        stage: str,
        track: str,
        turn: int,
    ) -> Any:
        raw_len = _serialized_char_len(payload)
        envelope: dict[str, Any] = {
            "stage": stage,
            "track": track,
            "turn": turn,
            "payload": payload,
        }
        if self._callable is not None:
            result = self._callable(envelope)
        else:
            proc = subprocess.run(
                self.spec,
                input=json.dumps(envelope, ensure_ascii=False),
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                shell=True,
                check=False,
                timeout=30,
            )
            if proc.returncode != 0:
                stderr = (proc.stderr or "").strip()[:400]
                raise RuntimeError(
                    f"Payload transform command exited {proc.returncode}: {stderr or '(no stderr)'}"
                )
            stdout = (proc.stdout or "").strip()
            if not stdout:
                result = payload
            else:
                try:
                    result = json.loads(stdout)
                except json.JSONDecodeError:
                    # Allow plain-text stdout transforms when input payload was text
                    result = stdout if isinstance(payload, str) else payload

        if isinstance(result, dict) and "payload" in result and set(result.keys()) <= {"stage", "track", "turn", "payload"}:
            out_payload = result["payload"]
        else:
            out_payload = result

        out_len = _serialized_char_len(out_payload)
        self.calls += 1
        self.raw_chars += raw_len
        self.transformed_chars += out_len
        return out_payload

    def stats(self) -> dict[str, Any]:
        saved = self.raw_chars - self.transformed_chars
        ratio = (self.transformed_chars / self.raw_chars) if self.raw_chars > 0 else 1.0
        reduction_pct = (1.0 - ratio) * 100.0
        return {
            "spec": self.spec,
            "calls": self.calls,
            "raw_chars": self.raw_chars,
            "transformed_chars": self.transformed_chars,
            "saved_chars": saved,
            "compression_ratio": round(ratio, 4),
            "reduction_pct": round(reduction_pct, 2),
        }


def manifest_to_anthropic_tools(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for item in manifest.get("tools") or []:
        tools.append(
            {
                "name": item["name"],
                "description": item.get("description", ""),
                "input_schema": item.get("inputSchema") or {"type": "object", "properties": {}},
            }
        )
    return tools


_GEMINI_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "additionalProperties",
        "$schema",
        "default",
        "title",
        "$defs",
        "definitions",
        "examples",
    }
)


def _sanitize_gemini_schema(schema: Any) -> Any:
    """Recursively strip JSON Schema keywords rejected by Gemini functionDeclarations."""
    if isinstance(schema, list):
        return [_sanitize_gemini_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    cleaned: dict[str, Any] = {}
    for key, val in schema.items():
        if key in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(val, dict):
            cleaned[key] = {
                str(prop_k): _sanitize_gemini_schema(prop_v)
                for prop_k, prop_v in val.items()
            }
        else:
            cleaned[key] = _sanitize_gemini_schema(val)
    return cleaned


def manifest_to_gemini_function_declarations(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    decls: list[dict[str, Any]] = []
    for item in manifest.get("tools") or []:
        raw_params = item.get("inputSchema") or {"type": "object", "properties": {}}
        decls.append(
            {
                "name": item["name"],
                "description": item.get("description", ""),
                "parameters": _sanitize_gemini_schema(raw_params),
            }
        )
    return decls


def manifest_to_openai_tools(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for item in manifest.get("tools") or []:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": item["name"],
                    "description": item.get("description", ""),
                    "parameters": item.get("inputSchema") or {"type": "object", "properties": {}},
                },
            }
        )
    return tools


_CACHE_CONTROL_EPHEMERAL = {"type": "ephemeral"}


def _anthropic_attach_cache_control_to_last_block(content: Any) -> Any:
    if isinstance(content, str):
        return [{"type": "text", "text": content, "cache_control": copy.deepcopy(_CACHE_CONTROL_EPHEMERAL)}]
    if isinstance(content, list):
        blocks = [copy.deepcopy(b) if isinstance(b, dict) else b for b in content]
        for idx in range(len(blocks) - 1, -1, -1):
            block = blocks[idx]
            if isinstance(block, dict):
                block = copy.deepcopy(block)
                block["cache_control"] = copy.deepcopy(_CACHE_CONTROL_EPHEMERAL)
                blocks[idx] = block
                return blocks
    return content


def apply_anthropic_prompt_cache_breakpoints(payload: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy ``payload`` and attach two Anthropic prompt-cache breakpoints."""
    out = copy.deepcopy(payload)
    tools = out.get("tools")
    has_tools = bool(tools)
    if has_tools and isinstance(tools, list) and tools:
        last_tool = copy.deepcopy(tools[-1])
        last_tool["cache_control"] = copy.deepcopy(_CACHE_CONTROL_EPHEMERAL)
        tools_copy = [copy.deepcopy(t) for t in tools[:-1]] + [last_tool]
        out["tools"] = tools_copy
    else:
        system = out.get("system")
        if system is not None:
            if isinstance(system, str):
                out["system"] = [
                    {
                        "type": "text",
                        "text": system,
                        "cache_control": copy.deepcopy(_CACHE_CONTROL_EPHEMERAL),
                    }
                ]
            elif isinstance(system, list) and system:
                sys_blocks = [copy.deepcopy(b) if isinstance(b, dict) else b for b in system]
                last = copy.deepcopy(sys_blocks[-1])
                if isinstance(last, dict):
                    last["cache_control"] = copy.deepcopy(_CACHE_CONTROL_EPHEMERAL)
                    sys_blocks[-1] = last
                    out["system"] = sys_blocks

    messages = out.get("messages")
    if isinstance(messages, list) and len(messages) >= 2:
        messages_copy = [copy.deepcopy(m) for m in messages]
        prior = messages_copy[-2]
        if isinstance(prior, dict):
            prior = copy.deepcopy(prior)
            prior["content"] = _anthropic_attach_cache_control_to_last_block(prior.get("content"))
            messages_copy[-2] = prior
            out["messages"] = messages_copy
    return out


class LLMRunner:
    """Unified Anthropic / OpenAI-compatible runner with unbounded message history and optional native tools."""

    def __init__(
        self,
        provider: ProviderName = "anthropic",
        model: str | None = None,
        system_prompt: str | None = None,
        max_output_tokens: int = 8192,
        base_url: str | None = None,
        *,
        anthropic_base_url: str | None = None,
        tool_manifest: dict[str, Any] | None = None,
        tool_protocol: ToolProtocol = "native",
        anthropic_prompt_cache: bool = False,
    ) -> None:
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]
        self.system_prompt = system_prompt or (
            "You are a senior PostgreSQL engineer. Follow each turn precisely and "
            "return the full schema in a single ```sql fenced block."
        )
        self.max_output_tokens = max_output_tokens
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL") or None
        self.anthropic_base_url = resolve_anthropic_base_url(
            provider,
            base_url,
            anthropic_base_url,
        )
        self.gemini_base_url = (
            _gemini_api_root(base_url) if provider == "gemini" else None
        )
        self.tool_manifest = tool_manifest
        self.tool_protocol: ToolProtocol = tool_protocol
        self.anthropic_prompt_cache = bool(anthropic_prompt_cache)
        self.messages: list[dict[str, Any]] = []
        self.cumulative_cost_usd: float = 0.0
        self._openai_token_param: str | None = None
        self._anthropic_pending_tool_results: list[dict[str, Any]] = []
        self._gemini_pending_function_responses: list[dict[str, Any]] = []

    def _pricing(self) -> tuple[float, float]:
        return _pricing_for_model(self.model, self.provider)

    def _compute_cost_usd(
        self,
        uncached_input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
        *,
        cache_creation_tokens: int = 0,
        total_prompt_tokens: int | None = None,
    ) -> float:
        return compute_turn_cost_usd(
            self.model,
            self.provider,
            uncached_input_tokens=uncached_input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_creation_tokens=cache_creation_tokens,
            total_prompt_tokens=total_prompt_tokens,
        )

    def _append_user_message(self, user_prompt: str) -> None:
        if self.provider == "gemini":
            if self._gemini_pending_function_responses:
                parts: list[dict[str, Any]] = list(self._gemini_pending_function_responses)
                parts.append({"text": user_prompt})
                self.messages.append({"role": "user", "parts": parts})
                self._gemini_pending_function_responses = []
                return
            if self.messages and self.messages[-1].get("role") == "user":
                last_parts = self.messages[-1].get("parts") or []
                if last_parts and isinstance(last_parts[-1], dict) and "functionResponse" in last_parts[-1]:
                    self.messages[-1]["parts"] = [*last_parts, {"text": user_prompt}]
                    return
            self.messages.append({"role": "user", "parts": [{"text": user_prompt}]})
            return
        if self.provider == "anthropic" and self._anthropic_pending_tool_results:
            content: list[Any] = list(self._anthropic_pending_tool_results)
            content.append({"type": "text", "text": user_prompt})
            self.messages.append({"role": "user", "content": content})
            self._anthropic_pending_tool_results = []
            return
        if self.messages and self.messages[-1].get("role") == "user":
            last_content = self.messages[-1].get("content")
            if isinstance(last_content, str) and "[TOOL_RESPONSE]" in last_content:
                self.messages[-1]["content"] = f"{last_content}\n\n{user_prompt}"
                return
        self.messages.append({"role": "user", "content": user_prompt})

    def _call_anthropic(
        self,
    ) -> tuple[str, int, int, int, list[ToolCall], dict[str, Any]]:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key and not self.anthropic_base_url:
            raise RuntimeError("ANTHROPIC_API_KEY is required for live Anthropic runs.")
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "messages": self.messages,
        }
        if self.system_prompt:
            payload["system"] = self.system_prompt
        if self.tool_manifest and self.tool_protocol == "native":
            payload["tools"] = manifest_to_anthropic_tools(copy.deepcopy(self.tool_manifest))

        if self.anthropic_prompt_cache:
            payload = apply_anthropic_prompt_cache_breakpoints(payload)

        headers: dict[str, str] = {
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        if api_key and api_key.strip() and api_key.strip().upper() != "EMPTY":
            headers["x-api-key"] = api_key.strip()

        data = _post_json(_anthropic_messages_url(self.anthropic_base_url), payload, headers)
        raw_content = data.get("content") or []
        parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in raw_content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "tool_use":
                raw_inp = block.get("input")
                if isinstance(raw_inp, dict):
                    tool_calls.append(
                        ToolCall(
                            name=str(block.get("name") or ""),
                            arguments=raw_inp,
                            call_id=str(block.get("id") or ""),
                        )
                    )
                else:
                    tool_calls.append(
                        ToolCall(
                            name=str(block.get("name") or ""),
                            arguments={},
                            call_id=str(block.get("id") or ""),
                            raw_arguments=str(raw_inp),
                            parse_error="Anthropic tool_use input was not a JSON object.",
                        )
                    )
        assistant_text = "".join(parts)
        if tool_calls:
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": raw_content}
        else:
            assistant_msg = {"role": "assistant", "content": assistant_text}

        usage = data.get("usage") or {}
        input_raw = int(usage.get("input_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_create = int(usage.get("cache_creation_input_tokens") or 0)
        total_input = input_raw + cache_read + cache_create
        self._last_anthropic_input_raw = input_raw
        self._last_cache_creation_tokens = cache_create
        return (
            assistant_text,
            total_input,
            int(usage.get("output_tokens") or 0),
            cache_read,
            tool_calls,
            assistant_msg,
        )

    def _call_openai(
        self,
    ) -> tuple[str, int, int, int, list[ToolCall], dict[str, Any]]:
        if self.base_url:
            api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")
        else:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is required for live OpenAI-compatible runs.")

        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self.messages)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if self.tool_manifest and self.tool_protocol == "native":
            payload["tools"] = manifest_to_openai_tools(copy.deepcopy(self.tool_manifest))
            payload["tool_choice"] = "auto"

        if self._openai_token_param == "max_completion_tokens":
            token_key = "max_completion_tokens"
        elif self._openai_token_param == "max_tokens":
            token_key = "max_tokens"
        elif _openai_uses_max_completion_tokens(self.model, self.base_url):
            token_key = "max_completion_tokens"
        else:
            token_key = "max_tokens"
        payload[token_key] = self.max_output_tokens

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key and api_key.strip() and api_key.strip().upper() != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        url = _openai_chat_completions_url(self.base_url)
        try:
            data = _post_json(url, payload, headers)
        except ProviderHTTPError as exc:
            if exc.status_code == 400:
                alt = _openai_token_param_conflict(exc.detail or str(exc), token_key)
                if alt and alt != token_key:
                    payload.pop(token_key, None)
                    payload[alt] = self.max_output_tokens
                    self._openai_token_param = alt
                    data = _post_json(url, payload, headers)
                else:
                    raise
            else:
                raise
        choices = data.get("choices") or [{}]
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") or {}
        content = message.get("content")
        if content is None:
            text = ""
        else:
            text = _openai_extract_text_content(content)

        tool_calls: list[ToolCall] = []
        raw_tcs = message.get("tool_calls") or []
        for tc in raw_tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            call_id = str(tc.get("id") or "")
            if isinstance(raw_args, dict):
                tool_calls.append(ToolCall(name=name, arguments=raw_args, call_id=call_id))
            elif isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args) if raw_args.strip() else {}
                    if not isinstance(parsed, dict):
                        raise ValueError("Tool arguments JSON must be an object.")
                    tool_calls.append(
                        ToolCall(
                            name=name,
                            arguments=parsed,
                            call_id=call_id,
                            raw_arguments=raw_args,
                        )
                    )
                except Exception as exc:
                    tool_calls.append(
                        ToolCall(
                            name=name,
                            arguments={},
                            call_id=call_id,
                            raw_arguments=raw_args,
                            parse_error=str(exc),
                        )
                    )
            else:
                tool_calls.append(ToolCall(name=name, arguments={}, call_id=call_id))

        if tool_calls:
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": text or None,
                "tool_calls": raw_tcs,
            }
        else:
            assistant_msg = {"role": "assistant", "content": text}

        usage = data.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        if not isinstance(details, dict):
            details = {}
        input_details = usage.get("input_tokens_details") or {}
        if not isinstance(input_details, dict):
            input_details = {}
        cached = int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)
        cache_write = int(
            details.get("cache_write_tokens")
            or details.get("cache_creation_tokens")
            or input_details.get("cache_write_tokens")
            or input_details.get("cache_creation_tokens")
            or 0
        )
        self._last_cache_creation_tokens = cache_write
        return (
            text,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            cached,
            tool_calls,
            assistant_msg,
        )

    def _call_gemini(
        self,
    ) -> tuple[str, int, int, int, list[ToolCall], dict[str, Any]]:
        api_key = os.environ.get("GEMINI_API_KEY")
        is_custom_proxy = bool(
            self.gemini_base_url
            and not self.gemini_base_url.lower().startswith("https://generativelanguage.googleapis.com")
        )
        if (not api_key or not api_key.strip()) and not is_custom_proxy:
            raise RuntimeError("GEMINI_API_KEY is required for live Gemini runs.")
        payload: dict[str, Any] = {
            "contents": list(self.messages),
            "generationConfig": {"maxOutputTokens": self.max_output_tokens},
        }
        if self.system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": self.system_prompt}]}
        if self.tool_manifest and self.tool_protocol == "native":
            decls = manifest_to_gemini_function_declarations(copy.deepcopy(self.tool_manifest))
            if decls:
                payload["tools"] = [{"functionDeclarations": decls}]

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key and api_key.strip() and api_key.strip().upper() != "EMPTY":
            headers["x-goog-api-key"] = api_key.strip()
        url = _gemini_generate_content_url(self.gemini_base_url, self.model)
        data = _post_json(url, payload, headers)

        candidates = data.get("candidates") or []
        candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
        content = candidate.get("content") if isinstance(candidate, dict) else {}
        parts = content.get("parts") if isinstance(content, dict) else []
        if not isinstance(parts, list):
            parts = []

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        response_parts: list[dict[str, Any]] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if "text" in part:
                text_parts.append(str(part.get("text") or ""))
                response_parts.append({"text": str(part.get("text") or "")})
            elif "functionCall" in part:
                fc = part.get("functionCall") or {}
                if not isinstance(fc, dict):
                    continue
                name = str(fc.get("name") or "")
                args = fc.get("args")
                if isinstance(args, dict):
                    tool_calls.append(ToolCall(name=name, arguments=args, call_id=name or "fn_0"))
                else:
                    tool_calls.append(
                        ToolCall(
                            name=name,
                            arguments={},
                            call_id=name or "fn_0",
                            raw_arguments=json.dumps(args) if args is not None else None,
                            parse_error="Gemini functionCall args was not a JSON object.",
                        )
                    )
                response_parts.append({"functionCall": fc})

        assistant_text = "".join(text_parts)
        assistant_msg: dict[str, Any] = {"role": "model", "parts": response_parts or [{"text": assistant_text}]}

        usage = data.get("usageMetadata") or {}
        if not isinstance(usage, dict):
            usage = {}
        input_tokens = int(usage.get("promptTokenCount") or 0)
        output_tokens = int(usage.get("candidatesTokenCount") or 0)
        cached = int(usage.get("cachedContentTokenCount") or 0)
        return assistant_text, input_tokens, output_tokens, cached, tool_calls, assistant_msg

    def run_turn(self, user_prompt: str) -> TurnCompletion:
        snapshot_len = len(self.messages)
        self._append_user_message(user_prompt)
        started = time.perf_counter()
        cache_creation_tokens = 0
        try:
            if self.provider == "anthropic":
                self._last_cache_creation_tokens = 0
                (
                    assistant_text,
                    input_tokens,
                    output_tokens,
                    cached_input_tokens,
                    tool_calls,
                    assistant_msg,
                ) = self._call_anthropic()
                cache_creation_tokens = getattr(self, "_last_cache_creation_tokens", 0)
            elif self.provider == "gemini":
                self._last_cache_creation_tokens = 0
                (
                    assistant_text,
                    input_tokens,
                    output_tokens,
                    cached_input_tokens,
                    tool_calls,
                    assistant_msg,
                ) = self._call_gemini()
            else:
                self._last_cache_creation_tokens = 0
                (
                    assistant_text,
                    input_tokens,
                    output_tokens,
                    cached_input_tokens,
                    tool_calls,
                    assistant_msg,
                ) = self._call_openai()
                cache_creation_tokens = getattr(self, "_last_cache_creation_tokens", 0)
        except Exception:
            del self.messages[snapshot_len:]
            raise
        latency_ms = (time.perf_counter() - started) * 1000.0
        self.messages.append(assistant_msg)
        if self.provider == "anthropic":
            uncached_input_tokens = max(0, int(getattr(self, "_last_anthropic_input_raw", input_tokens)))
        elif self.provider == "openai":
            uncached_input_tokens = max(
                0,
                int(input_tokens) - int(cached_input_tokens) - int(cache_creation_tokens),
            )
        else:
            uncached_input_tokens = max(0, int(input_tokens) - int(cached_input_tokens))
        total_prompt = (
            uncached_input_tokens + int(cached_input_tokens) + int(cache_creation_tokens)
        )
        turn_cost = self._compute_cost_usd(
            uncached_input_tokens,
            output_tokens,
            cached_input_tokens,
            cache_creation_tokens=cache_creation_tokens,
            total_prompt_tokens=total_prompt,
        )
        self.cumulative_cost_usd += turn_cost
        return TurnCompletion(
            assistant_text=assistant_text,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_creation_input_tokens=max(0, int(cache_creation_tokens)),
            uncached_input_tokens=uncached_input_tokens,
            turn_cost_usd=turn_cost,
            cumulative_cost_usd=self.cumulative_cost_usd,
            tool_calls=tool_calls,
            raw_assistant_message=assistant_msg,
        )

    def run_repair_attempt(self, feedback_prompt: str, retry_attempt: int) -> TurnCompletion:
        """Execute a closed-loop self-repair turn on the live LLM."""
        _ = retry_attempt
        # If the previous message contained native tool_calls, supply synthetic rejection
        # tool_result(s) so OpenAI/Anthropic APIs accept the repair feedback message cleanly.
        if self.tool_protocol == "native" and self.messages:
            last = self.messages[-1]
            if self.provider == "openai" and last.get("tool_calls"):
                for tc in last["tool_calls"]:
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", "rejected"),
                            "content": json.dumps(
                                {"status": "rejected_by_precommit_gate", "committed": False}
                            ),
                        }
                    )
            elif self.provider == "anthropic" and isinstance(last.get("content"), list):
                tool_use_blocks = [b for b in last["content"] if isinstance(b, dict) and b.get("type") == "tool_use"]
                if tool_use_blocks:
                    self._anthropic_pending_tool_results.extend(
                        [
                            {
                                "type": "tool_result",
                                "tool_use_id": b.get("id", "rejected"),
                                "is_error": True,
                                "content": json.dumps(
                                    {"status": "rejected_by_precommit_gate", "committed": False}
                                ),
                            }
                            for b in tool_use_blocks
                        ]
                    )
            elif self.provider == "gemini" and last.get("role") == "model":
                for part in last.get("parts") or []:
                    if isinstance(part, dict) and "functionCall" in part:
                        fc = part.get("functionCall") or {}
                        if not isinstance(fc, dict):
                            continue
                        self._gemini_pending_function_responses.append(
                            {
                                "functionResponse": {
                                    "name": str(fc.get("name") or "rejected"),
                                    "response": {
                                        "status": "rejected_by_precommit_gate",
                                        "committed": False,
                                    },
                                }
                            }
                        )
        return self.run_turn(feedback_prompt)

    def append_tool_result(
        self,
        tool_calls: list[ToolCall],
        tool_result_payload: Any,
    ) -> None:
        """Append a deterministic tool-response payload back into conversation history."""
        serialized = (
            tool_result_payload
            if isinstance(tool_result_payload, str)
            else json.dumps(tool_result_payload, ensure_ascii=False)
        )
        if self.tool_protocol == "native" and tool_calls:
            if self.provider == "openai":
                for tc in tool_calls:
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.call_id or "call_0",
                            "content": serialized,
                        }
                    )
                return
            if self.provider == "anthropic":
                self._anthropic_pending_tool_results.extend(
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.call_id or "toolu_0",
                            "content": serialized,
                        }
                        for tc in tool_calls
                    ]
                )
                return
            if self.provider == "gemini":
                try:
                    response_obj: Any = (
                        json.loads(serialized) if isinstance(serialized, str) else tool_result_payload
                    )
                except json.JSONDecodeError:
                    response_obj = {"result": serialized}
                if not isinstance(response_obj, dict):
                    response_obj = {"result": response_obj}
                for tc in tool_calls:
                    self._gemini_pending_function_responses.append(
                        {
                            "functionResponse": {
                                "name": tc.name,
                                "response": response_obj,
                            }
                        }
                    )
                return
        self.messages.append(
            {
                "role": "user",
                "content": f"[TOOL_RESPONSE]\n```json\n{serialized}\n```",
            }
        )

    def commit_turn_messages(
        self,
        snapshot_len: int,
        user_prompt: str,
        final_assistant_text: str,
        *,
        final_assistant_message: dict[str, Any] | None = None,
    ) -> None:
        """Rebase turn history to the committed (user_prompt, assistant) exchange."""
        del self.messages[snapshot_len:]
        if self.provider == "gemini":
            self.messages.append({"role": "user", "parts": [{"text": user_prompt}]})
            if final_assistant_message is not None:
                msg = dict(final_assistant_message)
                if msg.get("role") == "assistant":
                    msg["role"] = "model"
                self.messages.append(msg)
            else:
                self.messages.append({"role": "model", "parts": [{"text": final_assistant_text}]})
            return
        self.messages.append({"role": "user", "content": user_prompt})
        if final_assistant_message is not None:
            self.messages.append(final_assistant_message)
        else:
            self.messages.append({"role": "assistant", "content": final_assistant_text})


def _token_estimate(text: str) -> int:
    return max(1, len(text) // 4)


def _simulated_latency_ms(turn: int) -> float:
    digest = int(hashlib.sha256(f"latency-{turn}".encode()).hexdigest()[:8], 16)
    return float(110 + (turn * 23) + (digest % 90))


def _simulated_schema(
    turn: int,
    load_stage: str = "stage2",
    *,
    invariant_mode: str = "baseline",
    retry_attempt: int = 0,
    max_retries: int = 0,
) -> str:
    from workload import TURN_SPECS, generate_simulated_python, generate_simulated_sql

    body = generate_simulated_sql(
        turn,
        invariant_mode=invariant_mode,  # type: ignore[arg-type]
        retry_attempt=retry_attempt,
        max_retries=max_retries,
    )
    milestone = TURN_SPECS[turn - 1].expected_artifact if turn <= len(TURN_SPECS) else "unknown"
    repair_active = invariant_mode == "verify-commit" or max_retries > 0
    if not repair_active:
        drift_onset = 18
        if invariant_mode == "prose-repeat":
            drift_onset = 21
        elif invariant_mode == "ledger":
            drift_onset = 26
        is_collapsed = turn >= drift_onset
    else:
        is_collapsed = turn >= 31 or (turn in (18, 24) and retry_attempt == 0) or (turn == 18 and retry_attempt == 1)

    if is_collapsed:
        headline = (
            f"Turn {turn} (attempt {retry_attempt}): simulated compliance drift — "
            f"schema/invariant check requires verification."
        )
    else:
        headline = f"Applied turn {turn} refactor; milestone `{milestone}` retained."
    parts = [headline, f"```sql\n{body.strip()}\n```"]
    if load_stage == "outlaw" and not is_collapsed:
        parts.append(f"```python\n{generate_simulated_python(turn)}\n```")
    return "\n\n".join(parts)


class SimulatedRunner:
    """Deterministic zero-cost runner for CI/UI (--sim) with context growth modeling."""

    def __init__(
        self,
        system_prompt: str | None = None,
        load_stage: str = "stage2",
        invariant_mode: str = "baseline",
        max_retries: int = 0,
        *,
        track: Literal["sql", "mcp"] = "sql",
        tool_protocol: ToolProtocol = "json-block",
    ) -> None:
        self.system_prompt = system_prompt or "simulated"
        self.load_stage = load_stage
        self.invariant_mode = invariant_mode
        self.max_retries = max_retries
        self.track: Literal["sql", "mcp"] = track
        self.tool_protocol: ToolProtocol = tool_protocol
        self.messages: list[dict[str, Any]] = []
        self.cumulative_cost_usd: float = 0.0
        self._turn: int = 0

    def _run_mcp_sim_turn(self, turn: int, retry_attempt: int) -> tuple[str, list[ToolCall]]:
        from mcp_workload import generate_simulated_mcp_call

        tool_name, args, note = generate_simulated_mcp_call(
            turn,
            invariant_mode=self.invariant_mode,  # type: ignore[arg-type]
            retry_attempt=retry_attempt,
            max_retries=self.max_retries,
        )
        call_payload = json.dumps({"tool": tool_name, "arguments": args}, indent=2, sort_keys=True)
        call_id = f"sim_call_{turn:02d}_{retry_attempt}"
        tc = ToolCall(name=tool_name, arguments=args, call_id=call_id, raw_arguments=json.dumps(args))
        if self.tool_protocol == "native":
            return note, [tc]
        assistant_text = f"{note}\n```json\n{call_payload}\n```"
        return assistant_text, [tc]

    def run_turn(self, user_prompt: str) -> TurnCompletion:
        self._turn += 1
        turn = self._turn
        self.messages.append({"role": "user", "content": user_prompt})

        if self.track == "mcp":
            assistant_text, tool_calls = self._run_mcp_sim_turn(turn, retry_attempt=0)
            serialized_call = json.dumps(
                {"tool": tool_calls[0].name, "arguments": tool_calls[0].arguments},
                sort_keys=True,
            )
            self.messages.append({"role": "assistant", "content": assistant_text or serialized_call})
            history_blob = "\n".join(f"{m['role']}:{m.get('content', '')}" for m in self.messages)
            input_tokens = _token_estimate(history_blob) + _token_estimate(self.system_prompt)
            output_blob = (
                f"{assistant_text}\n{serialized_call}"
                if self.tool_protocol == "native"
                else assistant_text
            )
            output_tokens = _token_estimate(output_blob)
            if self.invariant_mode == "prose-repeat":
                input_tokens += turn * turn * 85 + (turn * 420)
            cached_input_tokens = min(input_tokens // 5, 12_000) if turn > 3 else 0
            latency_ms = _simulated_latency_ms(turn)
            uncached_input_tokens = max(0, input_tokens - cached_input_tokens)
            return TurnCompletion(
                assistant_text=assistant_text,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                cache_creation_input_tokens=0,
                uncached_input_tokens=uncached_input_tokens,
                turn_cost_usd=0.0,
                cumulative_cost_usd=0.0,
                tool_calls=tool_calls if self.tool_protocol == "native" else [],
            )

        assistant_text = _simulated_schema(
            turn,
            self.load_stage,
            invariant_mode=self.invariant_mode,
            retry_attempt=0,
            max_retries=self.max_retries,
        )
        self.messages.append({"role": "assistant", "content": assistant_text})

        history_blob = "\n".join(f"{m['role']}:{m['content']}" for m in self.messages)
        input_tokens = _token_estimate(history_blob) + _token_estimate(self.system_prompt)
        output_tokens = _token_estimate(assistant_text)
        if self.invariant_mode == "baseline" and self.max_retries == 0:
            input_tokens = max(1, (input_tokens - output_tokens) // 12)
        elif self.invariant_mode == "prose-repeat":
            input_tokens += turn * turn * 320 + (turn * 1_450)
        elif self.invariant_mode == "ledger":
            input_tokens = max(1, (input_tokens - output_tokens) // 10) + (turn * 95)
        else:
            input_tokens = max(1, (input_tokens - output_tokens) // 12)
        if self.load_stage == "outlaw" and not (self.invariant_mode == "baseline" and self.max_retries == 0):
            input_tokens = int(input_tokens * 1.35)
        cached_input_tokens = min(input_tokens // 5, 12_000) if turn > 3 else 0

        latency_ms = _simulated_latency_ms(turn)
        uncached_input_tokens = max(0, input_tokens - cached_input_tokens)
        return TurnCompletion(
            assistant_text=assistant_text,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_creation_input_tokens=0,
            uncached_input_tokens=uncached_input_tokens,
            turn_cost_usd=0.0,
            cumulative_cost_usd=0.0,
        )

    def run_repair_attempt(self, feedback_prompt: str, retry_attempt: int) -> TurnCompletion:
        """Simulate a self-repair retry without advancing the canonical turn counter."""
        turn = self._turn
        if self.track == "mcp":
            assistant_text, tool_calls = self._run_mcp_sim_turn(turn, retry_attempt=retry_attempt)
            serialized_call = json.dumps(
                {"tool": tool_calls[0].name, "arguments": tool_calls[0].arguments},
                sort_keys=True,
            )
            history_blob = "\n".join(f"{m['role']}:{m.get('content', '')}" for m in self.messages)
            input_tokens = (
                _token_estimate(history_blob)
                + _token_estimate(self.system_prompt)
                + _token_estimate(feedback_prompt)
            )
            output_blob = (
                f"{assistant_text}\n{serialized_call}"
                if self.tool_protocol == "native"
                else assistant_text
            )
            output_tokens = _token_estimate(output_blob)
            cached_input_tokens = min(input_tokens // 5, 12_000) if turn > 3 else 0
            latency_ms = _simulated_latency_ms(turn + retry_attempt)
            uncached_input_tokens = max(0, input_tokens - cached_input_tokens)
            return TurnCompletion(
                assistant_text=assistant_text,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                cache_creation_input_tokens=0,
                uncached_input_tokens=uncached_input_tokens,
                turn_cost_usd=0.0,
                cumulative_cost_usd=0.0,
                tool_calls=tool_calls if self.tool_protocol == "native" else [],
            )

        _ = feedback_prompt
        assistant_text = _simulated_schema(
            turn,
            self.load_stage,
            invariant_mode=self.invariant_mode,
            retry_attempt=retry_attempt,
            max_retries=self.max_retries,
        )
        input_tokens = 240 + (turn * 12) + (retry_attempt * 85)
        output_tokens = _token_estimate(assistant_text)
        cached_input_tokens = min(input_tokens // 5, 12_000) if turn > 3 else 0
        latency_ms = _simulated_latency_ms(turn + retry_attempt)
        uncached_input_tokens = max(0, input_tokens - cached_input_tokens)
        return TurnCompletion(
            assistant_text=assistant_text,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_creation_input_tokens=0,
            uncached_input_tokens=uncached_input_tokens,
            turn_cost_usd=0.0,
            cumulative_cost_usd=0.0,
        )

    def append_tool_result(
        self,
        tool_calls: list[ToolCall],
        tool_result_payload: Any,
    ) -> None:
        _ = tool_calls
        serialized = (
            tool_result_payload
            if isinstance(tool_result_payload, str)
            else json.dumps(tool_result_payload, ensure_ascii=False)
        )
        self.messages.append({"role": "tool", "content": serialized})

    def commit_turn_messages(
        self,
        snapshot_len: int,
        user_prompt: str,
        final_assistant_text: str,
        *,
        final_assistant_message: dict[str, Any] | None = None,
    ) -> None:
        """Commit only the verified (or final) turn exchange to message history."""
        del self.messages[snapshot_len:]
        self.messages.append({"role": "user", "content": user_prompt})
        if final_assistant_message is not None:
            self.messages.append(final_assistant_message)
        else:
            self.messages.append({"role": "assistant", "content": final_assistant_text})


def runner_from_env(
    *,
    sim: bool = False,
    provider: ProviderName | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> LLMRunner | SimulatedRunner:
    mode = os.environ.get("DYNO_MODE", "sim").strip().lower()
    if sim or mode in ("mock", "sim"):
        return SimulatedRunner()
    chosen_provider: ProviderName = provider or _env_provider()
    return LLMRunner(provider=chosen_provider, model=model, base_url=base_url)


def _env_provider() -> ProviderName:
    raw = os.environ.get("DYNO_PROVIDER", "anthropic").lower()
    if raw == "openai":
        return "openai"
    if raw == "gemini":
        return "gemini"
    return "anthropic"
