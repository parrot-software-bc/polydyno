from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest

from providers import (
    LLMRunner,
    ProviderHTTPError,
    _anthropic_messages_url,
    _gemini_generate_content_url,
    _openai_chat_completions_url,
    _openai_extract_text_content,
    _openai_token_param_conflict,
    _openai_uses_max_completion_tokens,
    _pricing_for_model,
    is_fatal_provider_error,
    is_retryable_provider_error,
    resolve_anthropic_base_url,
)


@pytest.mark.parametrize(
    "model,base,expected",
    [
        ("gpt-6.2", None, True),
        ("gpt-5-chat", None, True),
        ("gpt-4.1-mini", None, True),
        ("o4-mini", None, True),
        ("gpt-4-turbo", None, False),
        ("gpt-3.5-turbo", None, False),
        ("llama3", "http://127.0.0.1:11434/v1", False),
        ("gpt-5", "https://openrouter.ai/api/v1", True),
    ],
)
def test_openai_max_completion_tokens_selection(model: str, base: str | None, expected: bool) -> None:
    assert _openai_uses_max_completion_tokens(model, base) is expected


def test_pricing_longest_prefix_and_fallback() -> None:
    assert _pricing_for_model("gpt-4.1-preview-2025", "openai") == (2.0, 8.0)
    assert _pricing_for_model("gpt-6.2-astra", "openai") == (5.0, 20.0)
    assert _pricing_for_model("o4-reasoning", "openai") == (12.0, 48.0)
    assert _pricing_for_model("claude-sonnet-4-6-20250514", "anthropic") == (3.0, 15.0)
    assert _pricing_for_model("claude-opus-5-5-latest", "anthropic") == (15.0, 75.0)
    assert _pricing_for_model("totally-unknown-model", "openai") == (2.0, 8.0)
    assert _pricing_for_model("totally-unknown-model", "anthropic") == (3.0, 15.0)


def test_openai_token_param_conflict_swap() -> None:
    detail = "unsupported_parameter: max_tokens; use max_completion_tokens instead"
    assert _openai_token_param_conflict(detail, "max_tokens") == "max_completion_tokens"
    assert _openai_token_param_conflict("unsupported_parameter: max_completion_tokens", "max_completion_tokens") == "max_tokens"


def test_openai_list_content_parsing() -> None:
    blocks = [{"type": "text", "text": "hello"}, {"type": "text", "text": " world"}]
    assert _openai_extract_text_content(blocks) == "hello world"


def test_base_url_normalization() -> None:
    assert _openai_chat_completions_url("https://api.openai.com/v1").endswith("/chat/completions")
    assert _openai_chat_completions_url("https://proxy.example/v1/chat/completions").endswith(
        "/chat/completions"
    )
    assert _anthropic_messages_url("https://api.anthropic.com").endswith("/v1/messages")
    assert _anthropic_messages_url("https://api.anthropic.com/v1").endswith("/v1/messages")
    assert _anthropic_messages_url("https://proxy.example/v1/messages").endswith("/v1/messages")


def test_provider_error_classification() -> None:
    assert is_retryable_provider_error(ProviderHTTPError("x", status_code=429))
    assert is_retryable_provider_error(ProviderHTTPError("x", status_code=503))
    assert not is_retryable_provider_error(ProviderHTTPError("x", status_code=400))
    assert is_fatal_provider_error(ProviderHTTPError("x", status_code=401))


def test_openai_400_retries_with_alternate_token_param(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = LLMRunner(
        provider="openai",
        model="llama3",
        system_prompt="sys",
        base_url="http://127.0.0.1:11434/v1",
    )
    calls: list[dict] = []

    def fake_post(url, payload, headers, timeout=120):
        calls.append(payload)
        if len(calls) == 1:
            raise ProviderHTTPError(
                "bad",
                status_code=400,
                detail="unsupported_parameter max_tokens use max_completion_tokens",
            )
        return {
            "choices": [{"message": {"content": "ok", "role": "assistant"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    monkeypatch.setattr("providers._post_json", fake_post)
    completion = runner.run_turn("hi")
    assert completion.assistant_text == "ok"
    assert "max_completion_tokens" in calls[1]
    assert runner._openai_token_param == "max_completion_tokens"


def test_run_turn_rolls_back_messages_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = LLMRunner(provider="openai", model="gpt-4.1", system_prompt="sys")
    before = len(runner.messages)

    def boom(*_a, **_k):
        raise ProviderHTTPError("fail", status_code=500)

    monkeypatch.setattr("providers._post_json", boom)
    with pytest.raises(ProviderHTTPError):
        runner.run_turn("prompt")
    assert len(runner.messages) == before + 0


def test_anthropic_repair_queues_pending_tool_results(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = LLMRunner(
        provider="anthropic",
        model="claude-sonnet-4-5",
        system_prompt="sys",
        tool_protocol="native",
    )
    runner.messages.append(
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "tu1", "name": "get_quote", "input": {}},
            ],
        }
    )

    seen_payloads: list[dict] = []

    def fake_anthropic(self):
        seen_payloads.append(json.loads(json.dumps(self.messages)))
        return ("ok", 1, 1, 0, [], {"role": "assistant", "content": "ok"})

    monkeypatch.setattr(LLMRunner, "_call_anthropic", fake_anthropic)
    runner.run_repair_attempt("fix it", 1)
    assert seen_payloads
    last_user = [m for m in seen_payloads[-1] if m.get("role") == "user"][-1]
    assert isinstance(last_user["content"], list)
    kinds = {b.get("type") for b in last_user["content"] if isinstance(b, dict)}
    assert "tool_result" in kinds
    assert any(isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text") for b in last_user["content"])


def test_resolve_anthropic_base_url_fallback_to_shared_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    assert (
        resolve_anthropic_base_url("anthropic", "http://127.0.0.1:8000", None)
        == "http://127.0.0.1:8000"
    )
    assert resolve_anthropic_base_url("openai", "http://127.0.0.1:8000", None) is None
    assert (
        resolve_anthropic_base_url("anthropic", "http://127.0.0.1:8000", "https://explicit")
        == "https://explicit"
    )


def test_gemini_generate_content_url_shape() -> None:
    url = _gemini_generate_content_url(
        "https://generativelanguage.googleapis.com",
        "gemini-2.0-flash",
    )
    assert url.endswith("/v1beta/models/gemini-2.0-flash:generateContent")


def test_gemini_native_tool_call_and_usage_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = {
        "tools": [
            {
                "name": "get_quote",
                "description": "Fetch quote",
                "inputSchema": {"type": "object", "properties": {"symbol": {"type": "string"}}},
            }
        ]
    }
    runner = LLMRunner(
        provider="gemini",
        model="gemini-2.0-flash",
        system_prompt="sys",
        tool_manifest=manifest,
        tool_protocol="native",
    )
    captured: dict[str, Any] = {}

    def fake_post(url: str, payload: dict, headers: dict, timeout: float = 120) -> dict:
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Placing order"},
                            {"functionCall": {"name": "get_quote", "args": {"symbol": "AAPL"}}},
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 120,
                "candidatesTokenCount": 18,
                "cachedContentTokenCount": 5,
            },
        }

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr("providers._post_json", fake_post)
    completion = runner.run_turn("execute trade")
    assert captured["headers"]["x-goog-api-key"] == "test-gemini-key"
    assert captured["payload"]["tools"][0]["functionDeclarations"][0]["name"] == "get_quote"
    assert len(completion.tool_calls) == 1
    assert completion.tool_calls[0].name == "get_quote"
    assert completion.tool_calls[0].arguments == {"symbol": "AAPL"}
    assert completion.input_tokens == 120
    assert completion.output_tokens == 18
    assert completion.cached_input_tokens == 5
    assert "Placing order" in completion.assistant_text


def test_anthropic_cached_tokens_in_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = LLMRunner(provider="anthropic", model="claude-sonnet-4-5", system_prompt="sys")

    def fake_anthropic(self):
        self._last_anthropic_input_raw = 1000
        self._last_cache_creation_tokens = 0
        return ("ok", 1000, 100, 400, [], {"role": "assistant", "content": "ok"})

    monkeypatch.setattr(LLMRunner, "_call_anthropic", fake_anthropic)
    completion = runner.run_turn("hi")
    assert completion.cached_input_tokens == 400
    assert completion.turn_cost_usd > 0