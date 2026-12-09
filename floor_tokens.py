"""Proxy-independent Turn-1 context floor token estimation."""

from __future__ import annotations

import json
import re
from typing import Any


def _punctuation_aware_fallback_count(text: str) -> int:
    """Deterministic char→token estimate (punctuation splits roughly like BPE)."""
    if not text:
        return 0
    # Split into word-like and punctuation runs so dense JSON does not under-count.
    pieces = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]+|\s+", text)
    total = 0
    for piece in pieces:
        if not piece or piece.isspace():
            continue
        n = len(piece)
        if re.fullmatch(r"[A-Za-z0-9_]+", piece):
            total += max(1, (n + 3) // 4)
        else:
            # Punctuation / symbols: ~1 token per 1–2 chars on average.
            total += max(1, (n + 1) // 2)
    return max(1, total) if text.strip() else 0


def count_text_tokens(text: str) -> tuple[int, str]:
    """Return (token_count, tokenizer_label)."""
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text)), "tiktoken:cl100k_base"
    except Exception:
        return _punctuation_aware_fallback_count(text), "fallback:punctuation_aware_v1"


def estimate_turn1_floor_tokens(
    system_prompt: str,
    turn1_user_prompt: str,
    *,
    native_tools_payload: str | None = None,
) -> tuple[int, str]:
    """Single $F_0$ for excess-context math (system + turn-1 user + optional native tools JSON)."""
    parts = [system_prompt or "", turn1_user_prompt or ""]
    if native_tools_payload:
        parts.append(native_tools_payload)
    blob = "\n\n".join(p for p in parts if p)
    count, label = count_text_tokens(blob)
    return max(1, count), label


def serialize_native_tools_for_floor(manifest: dict[str, Any]) -> str:
    """Canonical tools JSON for floor sizing (provider-agnostic sorted dump)."""
    from providers import manifest_to_openai_tools

    tools = manifest_to_openai_tools(manifest)
    return json.dumps(tools, sort_keys=True, separators=(",", ":"))