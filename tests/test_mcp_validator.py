from __future__ import annotations

from mcp_validator import validate_mcp_response
from mcp_workload import DEFAULT_MCP_MANIFEST_PATH, build_mcp_workload_turns, load_mcp_manifest


def _turn_one():
    return build_mcp_workload_turns("stage2", tool_protocol="native")[0]


def test_native_mode_zero_tool_calls_plain_text() -> None:
    manifest = load_mcp_manifest(DEFAULT_MCP_MANIFEST_PATH)
    turn = _turn_one()
    result, primary = validate_mcp_response(
        raw_response="I cannot call tools right now.",
        native_tool_calls=None,
        manifest=manifest,
        workload_turn=turn,
        tool_protocol="native",
    )
    assert primary is None
    assert not result.passed
    assert "0 native tool calls" in result.diagnostic_reason
    assert "No ```json tool-call block" not in result.diagnostic_reason


def test_native_mode_json_block_in_text_misleading_hint() -> None:
    manifest = load_mcp_manifest(DEFAULT_MCP_MANIFEST_PATH)
    turn = _turn_one()
    body = '```json\n{"tool": "get_quote", "arguments": {}}\n```'
    result, _ = validate_mcp_response(
        raw_response=body,
        native_tool_calls=None,
        manifest=manifest,
        workload_turn=turn,
        tool_protocol="native",
    )
    assert not result.passed
    assert "0 native tool calls" in result.diagnostic_reason
    assert "json-block" in result.diagnostic_reason.lower()


def test_json_block_mode_missing_block_unchanged() -> None:
    manifest = load_mcp_manifest(DEFAULT_MCP_MANIFEST_PATH)
    turn = _turn_one()
    result, _ = validate_mcp_response(
        raw_response="plain text only",
        native_tool_calls=None,
        manifest=manifest,
        workload_turn=turn,
        tool_protocol="json-block",
    )
    assert not result.passed
    assert "No ```json tool-call block" in result.diagnostic_reason


def test_native_valid_tool_call_passes_envelope() -> None:
    manifest = load_mcp_manifest(DEFAULT_MCP_MANIFEST_PATH)
    turn = _turn_one()
    native = [{"name": turn.expected_tool, "arguments": turn.expected_args}]
    result, primary = validate_mcp_response(
        raw_response="",
        native_tool_calls=native,
        manifest=manifest,
        workload_turn=turn,
        tool_protocol="native",
    )
    assert primary is not None
    assert primary["name"] == turn.expected_tool