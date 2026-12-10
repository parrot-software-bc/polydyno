"""Mid-session MCP schema churn and Anthropic prompt-cache wiring."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from bundle_paths import bundle_data_root
from dyno_test import _parse_args, _validate_args
from mcp_schema_churn import (
    apply_manifest_churn_patch,
    compute_schema_churn_penalties,
    default_schema_churn_config_path,
    load_schema_churn_config,
)
from mcp_workload import load_mcp_manifest
from providers import LLMRunner, apply_anthropic_prompt_cache_breakpoints
from telemetry import (
    DynoRunSheet,
    TurnRecord,
    export_html_compare_chart,
    export_markdown_report_from_paths,
)


def test_manifest_patch_is_deterministic_and_preserves_canonical() -> None:
    manifest = load_mcp_manifest()
    canonical_snapshot = json.dumps(manifest, sort_keys=True)
    config = load_schema_churn_config(default_schema_churn_config_path())

    patched_a, event_a = apply_manifest_churn_patch(manifest, 10, config)
    patched_b, event_b = apply_manifest_churn_patch(manifest, 10, config)

    assert json.dumps(manifest, sort_keys=True) == canonical_snapshot
    assert event_a is not None and event_b is not None
    assert json.dumps(patched_a, sort_keys=True) == json.dumps(patched_b, sort_keys=True)
    assert event_a["delta_tools"] == 1
    assert "get_corporate_actions" in event_a["tools_added"]


def test_bundled_schema_churn_yaml_resolves_via_bundle_paths() -> None:
    root = bundle_data_root(Path(__file__).resolve().parents[1] / "mcp_schema_churn.py")
    bundled = root / "mcp_schema_churn.yaml"
    assert bundled.is_file()
    cfg = load_schema_churn_config(bundled)
    assert cfg.mutation_turns == (10, 20, 30, 40)


def test_anthropic_cache_breakpoints_mcp_tools_and_prior_history() -> None:
    runner = LLMRunner(
        provider="anthropic",
        model="claude-sonnet-4-5",
        system_prompt="sys",
        tool_manifest=load_mcp_manifest(),
        tool_protocol="native",
        anthropic_prompt_cache=True,
    )
    runner.messages = [
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "ok"},
    ]
    payload = {
        "model": runner.model,
        "messages": copy.deepcopy(runner.messages) + [{"role": "user", "content": "turn 2"}],
        "system": runner.system_prompt,
        "tools": [{"name": "a", "description": "d", "input_schema": {"type": "object"}},
                  {"name": "b", "description": "d2", "input_schema": {"type": "object"}}],
    }
    original_messages = copy.deepcopy(payload["messages"])
    original_tools = copy.deepcopy(payload["tools"])
    out = apply_anthropic_prompt_cache_breakpoints(payload)
    assert payload["messages"] == original_messages
    assert payload["tools"] == original_tools
    assert out["tools"][-1].get("cache_control") == {"type": "ephemeral"}
    prior = out["messages"][-2]
    blocks = prior["content"]
    assert isinstance(blocks, list) and blocks[-1].get("cache_control") == {"type": "ephemeral"}


def test_anthropic_cache_breakpoints_sql_system_and_prior_history() -> None:
    payload = {
        "model": "claude-sonnet-4-5",
        "system": "SQL engineer rules",
        "messages": [
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": [{"type": "text", "text": "ddl"}]},
            {"role": "user", "content": "turn 2"},
        ],
    }
    original = copy.deepcopy(payload)
    out = apply_anthropic_prompt_cache_breakpoints(payload)
    assert payload == original
    assert out["system"][0]["cache_control"] == {"type": "ephemeral"}
    prior_blocks = out["messages"][-2]["content"]
    assert prior_blocks[-1]["cache_control"] == {"type": "ephemeral"}
    assert "tools" not in out


def test_cli_rejects_schema_churn_on_sql_track() -> None:
    args = _parse_args(["--track", "sql", "--mcp-schema-churn", "scheduled"])
    with pytest.raises(SystemExit, match="requires --track mcp"):
        _validate_args(args)


def test_legacy_compare_sheet_without_new_fields(tmp_path: Path) -> None:
    legacy = DynoRunSheet(
        started_at="t0",
        provider="sim",
        model="simulated",
        turns=[
            TurnRecord(
                turn=1,
                latency_ms=1.0,
                input_tokens=100,
                output_tokens=10,
                cached_input_tokens=0,
                cumulative_cost_usd=0.0,
                retention_score="1/1",
                invariant_intact=True,
            )
        ],
        metadata={"track": "mcp"},
    )
    modern = legacy.model_copy(deep=True)
    modern.turns[0].schema_churn_event = True
    modern.turns[0].uncached_input_tokens = 50
    modern.metadata["schema_churn_reprefill_tokens_total"] = 12.0
    legacy_path = tmp_path / "legacy.json"
    modern_path = tmp_path / "modern.json"
    legacy_path.write_text(legacy.model_dump_json(), encoding="utf-8")
    modern_path.write_text(modern.model_dump_json(), encoding="utf-8")
    report_path = export_markdown_report_from_paths(str(legacy_path), str(modern_path))
    markdown = report_path.read_text(encoding="utf-8")
    assert "PolyScore" in markdown
    html_path = export_html_compare_chart(
        DynoRunSheet.model_validate_json(legacy_path.read_text(encoding="utf-8")),
        DynoRunSheet.model_validate_json(modern_path.read_text(encoding="utf-8")),
        results_dir=tmp_path,
    )
    assert html_path.is_file()


def test_penalty_clamping_with_zero_cached_tokens() -> None:
    turns = [
        TurnRecord(
            turn=1,
            latency_ms=1.0,
            input_tokens=100,
            output_tokens=10,
            cached_input_tokens=0,
            uncached_input_tokens=100,
            cumulative_cost_usd=0.0,
            retention_score="1/1",
            invariant_intact=True,
        ),
        TurnRecord(
            turn=10,
            latency_ms=1.0,
            input_tokens=200,
            output_tokens=10,
            cached_input_tokens=0,
            uncached_input_tokens=50,
            cumulative_cost_usd=0.0,
            retention_score="1/1",
            invariant_intact=True,
        ),
    ]
    reprefill, cost_pen = compute_schema_churn_penalties(turns, (10,))
    assert reprefill >= 0.0
    assert cost_pen >= 0.0