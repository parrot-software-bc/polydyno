"""Mid-session MCP tool manifest churn (tools/list_changed) helpers."""

from __future__ import annotations

import copy
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bundle_paths import bundle_data_root

_PKG_ROOT = bundle_data_root(__file__)
DEFAULT_MCP_SCHEMA_CHURN_PATH = _PKG_ROOT / "mcp_schema_churn.yaml"


@dataclass(frozen=True)
class MCPSchemaChurnConfig:
    mutation_turns: tuple[int, ...]
    decoy_tool: dict[str, Any]
    description_bump_tool: str
    description_bump_suffix: str


def default_schema_churn_config_path() -> Path:
    return DEFAULT_MCP_SCHEMA_CHURN_PATH


def load_schema_churn_config(path: Path | None = None) -> MCPSchemaChurnConfig:
    cfg_path = path if path is not None else DEFAULT_MCP_SCHEMA_CHURN_PATH
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    turns = tuple(int(t) for t in (raw.get("mutation_turns") or []))
    decoy = raw.get("decoy_tool") or {}
    if not isinstance(decoy, dict) or not decoy.get("name"):
        raise ValueError(f"Invalid decoy_tool in {cfg_path}")
    bump_tool = str(raw.get("description_bump_tool") or "get_orderbook")
    bump_suffix = str(raw.get("description_bump_suffix") or " [dyno-schema-rev-turn-{turn}]")
    return MCPSchemaChurnConfig(
        mutation_turns=turns,
        decoy_tool=decoy,
        description_bump_tool=bump_tool,
        description_bump_suffix=bump_suffix,
    )


def apply_manifest_churn_patch(
    manifest: dict[str, Any],
    turn: int,
    config: MCPSchemaChurnConfig,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return a new manifest and optional event metadata (never mutates ``manifest``)."""
    if turn not in config.mutation_turns:
        return copy.deepcopy(manifest), None

    before_json = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    out = copy.deepcopy(manifest)
    tools: list[dict[str, Any]] = list(out.get("tools") or [])
    out["tools"] = tools
    names_before = {t.get("name") for t in tools}
    added: list[str] = []
    updated: list[str] = []

    decoy = copy.deepcopy(config.decoy_tool)
    decoy_name = str(decoy.get("name"))
    if decoy_name and decoy_name not in names_before:
        schema = decoy.get("inputSchema") if isinstance(decoy.get("inputSchema"), dict) else {}
        props = dict(schema.get("properties") or {})
        props["as_of_turn"] = {"type": "integer", "minimum": 1, "default": turn}
        schema = {**schema, "properties": props}
        decoy["inputSchema"] = schema
        tools.append(decoy)
        added.append(decoy_name)

    bump_name = config.description_bump_tool
    for tool in tools:
        if tool.get("name") == bump_name:
            base = str(tool.get("description") or "")
            suffix = config.description_bump_suffix.format(turn=turn)
            if suffix not in base:
                tool["description"] = f"{base}{suffix}"
                updated.append(bump_name)
            break

    after_json = json.dumps(out, sort_keys=True, separators=(",", ":"))
    event = {
        "turn": turn,
        "tools_added": added,
        "tools_updated": updated,
        "delta_tools": len(added),
        "manifest_chars_before": len(before_json),
        "manifest_chars_after": len(after_json),
        "manifest_chars_delta": max(0, len(after_json) - len(before_json)),
    }
    return out, event


def format_tools_list_changed_notice(turn: int, event: dict[str, Any]) -> str:
    added = event.get("tools_added") or []
    updated = event.get("tools_updated") or []
    return (
        f"--- MCP Notification (tools/list_changed @ turn {turn}) ---\n"
        f"event: notifications/tools/list_changed\n"
        f"added: {json.dumps(added)}\n"
        f"updated: {json.dumps(updated)}\n"
        "The registered tool manifest has changed mid-session. "
        "Honor the updated native tool registry / manifest for subsequent turns.\n"
        "---"
    )


def _turn_cost_usd(turns: list[Any], index: int) -> float:
    if index < 0 or index >= len(turns):
        return 0.0
    cur = float(getattr(turns[index], "cumulative_cost_usd", 0.0) or 0.0)
    prev = float(getattr(turns[index - 1], "cumulative_cost_usd", 0.0) or 0.0) if index > 0 else 0.0
    return max(0.0, cur - prev)


def compute_schema_churn_penalties(
    turns: list[Any],
    mutation_turns: tuple[int, ...],
) -> tuple[float, float]:
    """Rep refill tokens and USD penalty (both clamped >= 0)."""
    if not turns or not mutation_turns:
        return 0.0, 0.0

    by_turn = {int(t.turn): t for t in turns}
    first_mut = min(mutation_turns)
    pre = [
        max(0, int(getattr(t, "uncached_input_tokens", 0) or 0))
        for t in turns
        if int(t.turn) < first_mut
    ]
    baseline_tokens = float(statistics.median(pre)) if pre else 0.0

    pre_costs = [_turn_cost_usd(turns, i) for i, t in enumerate(turns) if int(t.turn) < first_mut]
    baseline_cost = float(statistics.median(pre_costs)) if pre_costs else 0.0

    reprefill = 0.0
    cost_penalty = 0.0
    for mut_turn in mutation_turns:
        for affected in (mut_turn, mut_turn + 1):
            rec = by_turn.get(affected)
            if rec is None:
                continue
            uncached = max(0, int(getattr(rec, "uncached_input_tokens", 0) or 0))
            reprefill += max(0.0, float(uncached) - baseline_tokens)
            idx = next((i for i, t in enumerate(turns) if int(t.turn) == affected), None)
            if idx is not None:
                turn_cost = _turn_cost_usd(turns, idx)
                cost_penalty += max(0.0, turn_cost - baseline_cost)

    if baseline_tokens <= 0 and reprefill > 0:
        pass
    return max(0.0, reprefill), max(0.0, cost_penalty)