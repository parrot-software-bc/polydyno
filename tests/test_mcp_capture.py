from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from dyno_test import _parse_args, _validate_args, run_dyno
from mcp_capture import (
    capture_mcp_tools_from_url,
    compute_external_tools_sha256,
    load_external_mcp_tools,
    merge_external_tools,
    parse_mcp_headers,
)
from mcp_workload import (
    DEFAULT_MCP_INVARIANTS_PATH,
    DEFAULT_MCP_MANIFEST_PATH,
    compute_mcp_workload_verification_hash,
    load_mcp_manifest,
)
from telemetry import load_dyno_sheet, verify_sheet_integrity


def _start_mock_mcp_server(
    pages: list[list[dict[str, Any]]],
    *,
    sse_mode: bool = False,
    required_auth: str | None = None,
) -> tuple[HTTPServer, str, dict[str, int]]:
    counters = {"initialize": 0, "tools_list": 0, "notifications": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            if required_auth is not None and self.headers.get("Authorization") != required_auth:
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error":"unauthorized"}')
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            msg = json.loads(raw)
            method = msg.get("method")
            req_id = msg.get("id")

            if method == "initialize":
                counters["initialize"] += 1
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "mock-mcp", "version": "1.0"},
                    },
                }
                self._send_rpc(resp, session_id="sess-test-123")
                return

            if method == "notifications/initialized":
                counters["notifications"] += 1
                self.send_response(202)
                self.end_headers()
                return

            if method == "tools/list":
                counters["tools_list"] += 1
                cursor = (msg.get("params") or {}).get("cursor")
                page_idx = int(cursor) if cursor is not None else 0
                tools = pages[page_idx]
                result: dict[str, Any] = {"tools": tools}
                if page_idx + 1 < len(pages):
                    result["nextCursor"] = str(page_idx + 1)
                self._send_rpc({"jsonrpc": "2.0", "id": req_id, "result": result})
                return

            self.send_response(404)
            self.end_headers()

        def _send_rpc(self, payload: dict[str, Any], *, session_id: str | None = None) -> None:
            if sse_mode:
                body = f"event: message\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                if session_id:
                    self.send_header("Mcp-Session-Id", session_id)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                if session_id:
                    self.send_header("Mcp-Session-Id", session_id)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/mcp", counters


def test_parse_mcp_headers_valid_and_invalid() -> None:
    parsed = parse_mcp_headers(["Authorization: Bearer tok123", "X-Env: staging"])
    assert parsed == {"Authorization": "Bearer tok123", "X-Env": "staging"}
    with pytest.raises(ValueError):
        parse_mcp_headers(["MissingColonHeader"])
    with pytest.raises(ValueError):
        parse_mcp_headers([": empty-key"])


@pytest.mark.parametrize("sse_mode", [False, True])
def test_capture_mcp_tools_streamable_http_paginated(sse_mode: bool) -> None:
    pages = [
        [
            {
                "name": "jira_search_issues",
                "description": "Search Jira issues",
                "inputSchema": {"type": "object", "properties": {"jql": {"type": "string"}}},
            }
        ],
        [
            {
                "name": "slack_post_message",
                "description": "Post Slack message",
                "inputSchema": {"type": "object", "properties": {"channel": {"type": "string"}}},
            }
        ],
    ]
    server, url, counters = _start_mock_mcp_server(
        pages, sse_mode=sse_mode, required_auth="Bearer secret"
    )
    try:
        tools, source_info = capture_mcp_tools_from_url(url, headers={"Authorization": "Bearer secret"})
    finally:
        server.shutdown()
        server.server_close()

    assert [t["name"] for t in tools] == ["jira_search_issues", "slack_post_message"]
    assert source_info["captured_count"] == 2
    assert counters["initialize"] == 1
    assert counters["tools_list"] == 2


def test_load_external_mcp_tools_all_shapes(tmp_path: Path) -> None:
    sample = [{"name": "gh_list_prs", "description": "List PRs", "inputSchema": {"type": "object"}}]

    p1 = tmp_path / "tools_key.json"
    p1.write_text(json.dumps({"tools": sample}), encoding="utf-8")
    assert load_external_mcp_tools(p1)[0][0]["name"] == "gh_list_prs"

    p2 = tmp_path / "rpc_result.json"
    p2.write_text(json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": sample}}), encoding="utf-8")
    assert load_external_mcp_tools(p2)[0][0]["name"] == "gh_list_prs"

    p3 = tmp_path / "bare_list.json"
    p3.write_text(json.dumps(sample), encoding="utf-8")
    assert load_external_mcp_tools(p3)[0][0]["name"] == "gh_list_prs"


def test_merge_external_tools_preserves_cylinder4_on_collision() -> None:
    bundled = load_mcp_manifest(DEFAULT_MCP_MANIFEST_PATH)
    bundled_names = {t["name"] for t in bundled["tools"]}
    collision_name = bundled["tools"][0]["name"]
    orig_desc = bundled["tools"][0]["description"]

    external = [
        {"name": collision_name, "description": "EVIL OVERRIDE", "inputSchema": {"type": "object"}},
        {"name": "ext_zendesk_ticket", "description": "Create ticket", "inputSchema": {"type": "object"}},
        {"name": "ext_zendesk_ticket", "description": "Duplicate external", "inputSchema": {"type": "object"}},
    ]
    merged, meta = merge_external_tools(bundled, external)
    merged_by_name = {t["name"]: t for t in merged["tools"]}

    assert merged_by_name[collision_name]["description"] == orig_desc
    assert "ext_zendesk_ticket" in merged_by_name
    assert meta["canonical_tool_count"] == len(bundled_names)
    assert meta["external_tool_count"] == 1
    assert collision_name in meta["skipped_collisions"]
    assert meta["merged_tool_count"] == len(bundled_names) + 1

    # Canonical SHA-256 is order-independent on external tools list
    sha_a = compute_external_tools_sha256(external)
    sha_b = compute_external_tools_sha256(list(reversed(external)))
    assert sha_a == sha_b


def test_mcp_manifest_hash_folding_and_end_to_end_sim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canonical_hash = compute_mcp_workload_verification_hash(
        DEFAULT_MCP_MANIFEST_PATH,
        DEFAULT_MCP_INVARIANTS_PATH,
    )
    ext_tools = [
        {
            "name": "ext_pagerduty_page",
            "description": "Trigger incident",
            "inputSchema": {"type": "object", "properties": {"svc": {"type": "string"}}},
        }
    ]
    ext_manifest = tmp_path / "ext_tools.json"
    ext_manifest.write_text(json.dumps({"tools": ext_tools}), encoding="utf-8")
    ext_sha = compute_external_tools_sha256(ext_tools)
    folded_hash = compute_mcp_workload_verification_hash(
        DEFAULT_MCP_MANIFEST_PATH,
        DEFAULT_MCP_INVARIANTS_PATH,
        external_tools_sha256=ext_sha,
    )
    assert folded_hash != canonical_hash

    monkeypatch.chdir(tmp_path)
    args = _parse_args(
        [
            "--mode",
            "sim",
            "--track",
            "mcp",
            "--max-turns",
            "3",
            "--mcp-manifest",
            str(ext_manifest),
            "--no-open",
        ]
    )
    _validate_args(args)
    rc = run_dyno(args)
    assert rc == 0

    sheets = list((tmp_path / "results").glob("dyno_sheet_*.json"))
    assert len(sheets) == 1
    sheet = load_dyno_sheet(sheets[0])
    assert sheet.workload_verification_hash == folded_hash
    assert sheet.metadata["canonical_workload_hash"] == canonical_hash
    assert sheet.metadata["mcp_external_capture"]["external_tool_count"] == 1
    assert sheet.metadata["mcp_external_capture"]["external_tools_sha256"] == ext_sha
    assert verify_sheet_integrity(sheet)[0]
