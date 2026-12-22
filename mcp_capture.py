"""Bring-Your-Own MCP Server tool capture (Streamable HTTP / SSE / JSON manifest)."""

from __future__ import annotations

import copy
import hashlib
import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

MCP_PROTOCOL_VERSION = "2025-03-26"
MAX_TOOLS_LIST_PAGES = 50


def parse_mcp_headers(raw_headers: list[str] | None) -> dict[str, str]:
    """Parse repeatable ``KEY:VALUE`` CLI headers into a dict."""
    parsed: dict[str, str] = {}
    for entry in raw_headers or []:
        if ":" not in entry:
            raise ValueError(f"Invalid --mcp-header '{entry}': expected 'Key: Value'.")
        key, _, val = entry.partition(":")
        key_clean = key.strip()
        if not key_clean:
            raise ValueError(f"Invalid --mcp-header '{entry}': empty header name.")
        parsed[key_clean] = val.strip()
    return parsed


def _parse_sse_json_messages(raw_text: str) -> list[dict[str, Any]]:
    """Extract JSON object payloads from SSE ``data:`` frames."""
    messages: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        blob = "\n".join(data_lines).strip()
        data_lines.clear()
        if not blob or blob == "[DONE]":
            return
        try:
            obj = json.loads(blob)
            if isinstance(obj, dict):
                messages.append(obj)
        except json.JSONDecodeError:
            pass

    for line in raw_text.splitlines():
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
        elif not line.strip():
            _flush()
    _flush()
    return messages


def _normalize_tool_entry(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    name = str(item.get("name") or "").strip()
    if not name:
        return None
    schema = item.get("inputSchema")
    if schema is None:
        schema = item.get("input_schema")
    if schema is None:
        schema = item.get("parameters")
    if not isinstance(schema, dict):
        schema = {"type": "object", "properties": {}}
    normalized: dict[str, Any] = {
        "name": name,
        "description": str(item.get("description") or ""),
        "inputSchema": copy.deepcopy(schema),
    }
    if "category" in item and isinstance(item["category"], str):
        normalized["category"] = item["category"]
    return normalized


def _extract_tools_from_payload(payload: Any) -> tuple[list[dict[str, Any]], str | None]:
    """Extract (normalized_tools, next_cursor) from JSON-RPC, manifest dict, or bare list."""
    next_cursor: str | None = None
    raw_tools: Any = None
    if isinstance(payload, list):
        raw_tools = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("result"), dict):
            res = payload["result"]
            raw_tools = res.get("tools")
            nc = res.get("nextCursor")
            next_cursor = str(nc) if nc else None
        elif isinstance(payload.get("tools"), list):
            raw_tools = payload["tools"]
            nc = payload.get("nextCursor")
            next_cursor = str(nc) if nc else None
    tools: list[dict[str, Any]] = []
    if isinstance(raw_tools, list):
        for item in raw_tools:
            norm = _normalize_tool_entry(item)
            if norm is not None:
                tools.append(norm)
    return tools, next_cursor


def _http_post_mcp(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], str]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        **headers,
    }
    request = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    context = ssl.create_default_context()
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
            status = getattr(response, "status", 200)
            resp_headers = {k.lower(): v for k, v in response.headers.items()}
            raw = response.read().decode("utf-8", errors="replace")
            return status, resp_headers, raw
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(
            f"MCP HTTP {exc.code} from {url}: {detail or exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"MCP request to {url} failed: {exc.reason}") from exc


def _decode_jsonrpc_response(raw_text: str, content_type: str, expected_id: int | None = None) -> dict[str, Any]:
    ct = (content_type or "").lower()
    if "text/event-stream" in ct or raw_text.lstrip().startswith(("event:", "data:")):
        msgs = _parse_sse_json_messages(raw_text)
        if expected_id is not None:
            for msg in msgs:
                if msg.get("id") == expected_id:
                    return msg
        for msg in msgs:
            if "result" in msg or "error" in msg or "tools" in msg:
                return msg
        if msgs:
            return msgs[-1]
        raise RuntimeError("MCP SSE response contained no JSON-RPC payload.")
    stripped = raw_text.strip()
    if not stripped:
        return {}
    parsed = json.loads(stripped)
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and (expected_id is None or item.get("id") == expected_id):
                return item
        return parsed[0] if parsed and isinstance(parsed[0], dict) else {}
    if not isinstance(parsed, dict):
        raise RuntimeError("Expected JSON object from MCP server.")
    return parsed


def _discover_legacy_sse_endpoint(
    url: str,
    headers: dict[str, str],
    *,
    timeout: float = 10.0,
) -> str | None:
    """Attempt legacy HTTP+SSE endpoint event discovery on GET."""
    req_headers = {"Accept": "text/event-stream", **headers}
    request = urllib.request.Request(url, headers=req_headers, method="GET")
    context = ssl.create_default_context()
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
            event_type = ""
            for _ in range(40):
                raw_line = response.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("event:"):
                    event_type = line[6:].strip()
                elif line.startswith("data:") and event_type == "endpoint":
                    ep = line[5:].strip()
                    if ep:
                        return urllib.parse.urljoin(url, ep)
    except Exception:
        return None
    return None


def capture_mcp_tools_from_url(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Capture ``tools/list`` from an MCP Streamable HTTP (or SSE) server."""
    base_headers = dict(headers or {})
    target_url = url.strip()
    session_id: str | None = None
    transport = "streamable-http"

    init_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "polydyno", "version": "0.7.2"},
        },
    }
    try:
        _, resp_headers, init_raw = _http_post_mcp(
            target_url, init_payload, base_headers, timeout=timeout
        )
        session_id = resp_headers.get("mcp-session-id")
        if init_raw.strip():
            init_obj = _decode_jsonrpc_response(
                init_raw, resp_headers.get("content-type", ""), expected_id=1
            )
            if "error" in init_obj:
                raise RuntimeError(f"MCP initialize error from {target_url}: {init_obj['error']}")
    except RuntimeError as first_err:
        discovered = _discover_legacy_sse_endpoint(target_url, base_headers, timeout=timeout)
        if not discovered:
            raise first_err
        transport = "legacy-sse"
        target_url = discovered
        _, resp_headers, _ = _http_post_mcp(
            target_url, init_payload, base_headers, timeout=timeout
        )
        session_id = resp_headers.get("mcp-session-id")

    call_headers = dict(base_headers)
    if session_id:
        call_headers["Mcp-Session-Id"] = session_id

    # Best-effort initialized notification (some servers return 202/204 or ignore)
    try:
        _http_post_mcp(
            target_url,
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            call_headers,
            timeout=timeout,
        )
    except Exception:
        pass

    captured: list[dict[str, Any]] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    req_id = 2
    pages = 0
    while pages < MAX_TOOLS_LIST_PAGES:
        pages += 1
        params: dict[str, Any] = {}
        if cursor:
            params["cursor"] = cursor
        list_payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/list",
            "params": params,
        }
        _, resp_headers, list_raw = _http_post_mcp(
            target_url, list_payload, call_headers, timeout=timeout
        )
        decoded = _decode_jsonrpc_response(
            list_raw, resp_headers.get("content-type", ""), expected_id=req_id
        )
        if "error" in decoded:
            raise RuntimeError(f"MCP tools/list error from {target_url}: {decoded['error']}")
        page_tools, next_cursor = _extract_tools_from_payload(decoded)
        captured.extend(page_tools)
        req_id += 1
        if not next_cursor or next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor

    source_info = {
        "kind": "url",
        "url": url.strip(),
        "transport": transport,
        "pages": pages,
        "captured_count": len(captured),
    }
    return captured, source_info


def load_external_mcp_tools(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load external MCP tools from a JSON manifest, JSON-RPC response, or bare tool list."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    tools, _ = _extract_tools_from_payload(raw)
    if not tools:
        raise ValueError(f"No valid MCP tools found in external manifest: {p}")
    source_info = {
        "kind": "file",
        "path": str(p.resolve()),
        "captured_count": len(tools),
    }
    return tools, source_info


def compute_external_tools_sha256(tools: list[dict[str, Any]]) -> str:
    ordered = sorted(
        (t for t in tools if isinstance(t, dict)),
        key=lambda t: (
            str(t.get("name") or ""),
            json.dumps(t, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        ),
    )
    canonical_blob = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical_blob.encode("utf-8")).hexdigest()


def merge_external_tools(
    canonical_manifest: dict[str, Any],
    external_tools: list[dict[str, Any]],
    *,
    sources: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge external MCP tools onto bundled Cylinder 4 tools (bundled tools win collisions)."""
    merged = copy.deepcopy(canonical_manifest)
    canonical_list = list(merged.get("tools") or [])
    seen_names: set[str] = {str(t.get("name")) for t in canonical_list if isinstance(t, dict) and t.get("name")}
    canonical_names = set(seen_names)

    added_tools: list[dict[str, Any]] = []
    skipped_collisions: list[str] = []
    for raw_tool in external_tools:
        norm = _normalize_tool_entry(raw_tool)
        if norm is None:
            continue
        tname = norm["name"]
        if tname in seen_names:
            if tname in canonical_names:
                skipped_collisions.append(tname)
            continue
        seen_names.add(tname)
        added_tools.append(norm)

    merged["tools"] = canonical_list + added_tools
    external_sha = compute_external_tools_sha256(added_tools)
    merged_sha = compute_external_tools_sha256(merged["tools"])
    meta = {
        "sources": list(sources or []),
        "canonical_tool_count": len(canonical_list),
        "external_tool_count": len(added_tools),
        "merged_tool_count": len(merged["tools"]),
        "skipped_collisions": skipped_collisions,
        "external_tools_sha256": external_sha,
        "merged_manifest_sha256": merged_sha,
    }
    return merged, meta
