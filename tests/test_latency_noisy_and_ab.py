from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from dyno_test import _parse_args, _validate_args, main, run_ab, run_compare
from mcp_workload import (
    DEFAULT_MCP_INVARIANTS_PATH,
    DEFAULT_MCP_MANIFEST_PATH,
    build_mcp_tool_response,
    compute_mcp_workload_verification_hash,
)
from telemetry import (
    DynoRunSheet,
    TurnRecord,
    compute_latency_stats,
    export_dyno_sheet,
    export_html_compare_chart,
    export_markdown_report,
    finalize_polyscore,
    load_dyno_sheet,
    verify_sheet_integrity,
)
from timeslip import export_compare_timeslip_html, export_timeslip_html
from workload import build_workload_turns, compute_workload_verification_hash


def _turn(turn: int, *, latency_ms: float = 100.0) -> TurnRecord:
    return TurnRecord(
        turn=turn,
        latency_ms=latency_ms,
        input_tokens=5_000 + turn * 500,
        output_tokens=200,
        cumulative_cost_usd=0.01 * turn,
        retention_score="4/4",
        invariant_intact=True,
    )


def test_compute_latency_stats_exact() -> None:
    empty = compute_latency_stats([])
    assert empty == {
        "total_wall_ms": 0.0,
        "avg_latency_ms": 0.0,
        "median_latency_ms": 0.0,
        "p95_latency_ms": 0.0,
    }

    turns = [_turn(i + 1, latency_ms=ms) for i, ms in enumerate([100.0, 200.0, 300.0, 400.0, 1000.0])]
    stats = compute_latency_stats(turns)
    assert stats["total_wall_ms"] == pytest.approx(2000.0)
    assert stats["avg_latency_ms"] == pytest.approx(400.0)
    assert stats["median_latency_ms"] == pytest.approx(300.0)
    assert stats["p95_latency_ms"] == pytest.approx(1000.0)


def test_noisy_returns_mcp_and_sql_deterministic_and_hashed() -> None:
    # MCP: off is minimal; realistic < heavy; deterministic
    off_resp = build_mcp_tool_response(3, "get_quote", {"symbol": "AAPL"}, load="stage2", noisy_returns="off")
    real_resp = build_mcp_tool_response(3, "get_quote", {"symbol": "AAPL"}, load="stage2", noisy_returns="realistic")
    heavy_resp = build_mcp_tool_response(3, "get_quote", {"symbol": "AAPL"}, load="stage2", noisy_returns="heavy")

    assert "_gateway_telemetry" not in off_resp
    assert "_gateway_telemetry" in real_resp
    assert "_execution_audit_log" in heavy_resp
    assert len(json.dumps(off_resp)) < len(json.dumps(real_resp)) < len(json.dumps(heavy_resp))
    assert real_resp == build_mcp_tool_response(3, "get_quote", {"symbol": "AAPL"}, load="stage2", noisy_returns="realistic")

    # SQL: off identical; realistic < heavy
    sql_off = build_workload_turns("stage2", noisy_returns="off")
    sql_real = build_workload_turns("stage2", noisy_returns="realistic")
    sql_heavy = build_workload_turns("stage2", noisy_returns="heavy")
    assert len(sql_off[1].prompt) < len(sql_real[1].prompt) < len(sql_heavy[1].prompt)

    # Hashes stay backward-compatible when off and diverge when realistic/heavy
    h_mcp_off = compute_mcp_workload_verification_hash(DEFAULT_MCP_MANIFEST_PATH, DEFAULT_MCP_INVARIANTS_PATH)
    h_mcp_real = compute_mcp_workload_verification_hash(
        DEFAULT_MCP_MANIFEST_PATH, DEFAULT_MCP_INVARIANTS_PATH, noisy_returns="realistic"
    )
    assert h_mcp_off != h_mcp_real

    schema_path = Path(__file__).resolve().parent.parent / "schema.sql"
    inv_path = Path(__file__).resolve().parent.parent / "invariants.yaml"
    h_sql_off = compute_workload_verification_hash(schema_path, inv_path)
    h_sql_heavy = compute_workload_verification_hash(schema_path, inv_path, noisy_returns="heavy")
    assert h_sql_off != h_sql_heavy


def test_sim_vs_live_compare_refused_by_default_and_allowed_with_flag(tmp_path: Path) -> None:
    sim_sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="simulated",
        total_turns=2,
        metadata={"mode": "sim", "tag": "sim-run"},
        turns=[_turn(1, latency_ms=10.0), _turn(2, latency_ms=12.0)],
    )
    live_sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="anthropic",
        model="claude-sonnet-5-5",
        total_turns=2,
        metadata={"mode": "live", "tag": "live-run"},
        turns=[_turn(1, latency_ms=800.0), _turn(2, latency_ms=900.0)],
    )
    finalize_polyscore(sim_sheet)
    finalize_polyscore(live_sheet)
    sim_path = export_dyno_sheet(sim_sheet, tmp_path / "sim.json")
    live_path = export_dyno_sheet(live_sheet, tmp_path / "live.json")

    # 1. CLI refuses by default with non-zero exit
    rc_refused = run_compare(str(sim_path), str(live_path), no_open=True)
    assert rc_refused != 0

    # 2. CLI allows with --allow-mixed-modes
    rc_allowed = run_compare(
        str(sim_path), str(live_path), no_open=True, allow_mixed_modes=True
    )
    assert rc_allowed == 0

    # 3. Library export_html_compare_chart stays non-fatal with loud red warning banner
    cmp_html_path = export_html_compare_chart(sim_sheet, live_sheet, tmp_path / "cmp.html")
    cmp_html = cmp_html_path.read_text(encoding="utf-8")
    assert 'class="mode-warn"' in cmp_html
    assert "SIMULATED" in cmp_html
    assert "LIVE API" in cmp_html

    # Markdown and Timeslip also render mode badges and warning
    md = export_markdown_report(sim_sheet, tmp_path / "cmp.md", compare_sheet=live_sheet).read_text(encoding="utf-8")
    assert "SIMULATED" in md and "LIVE API" in md
    slip = export_compare_timeslip_html(
        sim_sheet, live_sheet, chart_filename="cmp.html", results_dir=tmp_path / "slip.html"
    ).read_text(encoding="utf-8")
    assert "SIMULATED" in slip and "LIVE API" in slip and "MIXED MODES" in slip

    solo_slip = export_timeslip_html(
        live_sheet, chart_filename="solo.html", results_dir=tmp_path / "solo_slip.html"
    ).read_text(encoding="utf-8")
    assert "LIVE API" in solo_slip and "MED / P95 / WALL" in solo_slip


def test_ab_sim_mcp_end_to_end_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    # Create a deterministic Python payload transform plugin that trims noisy telemetry keys
    plugin_file = tmp_path / "trim_plugin.py"
    plugin_file.write_text(
        "def transform_payload(envelope):\n"
        "    payload = envelope['payload']\n"
        "    if envelope.get('stage') == 'tool_response' and isinstance(payload, dict):\n"
        "        return {k: v for k, v in payload.items() if not k.startswith('_')}\n"
        "    return payload\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    rc = main(
        [
            "--ab",
            "--mode",
            "sim",
            "--track",
            "mcp",
            "--max-turns",
            "4",
            "--noisy-returns",
            "realistic",
            "--tuned-payload-transform",
            "trim_plugin:transform_payload",
            "--no-open",
        ]
    )
    assert rc == 0

    results = tmp_path / "results"
    sheets = sorted(results.glob("dyno_sheet_*.json"))
    assert len(sheets) == 2
    s_a, s_b = load_dyno_sheet(sheets[0]), load_dyno_sheet(sheets[1])
    assert {s_a.metadata.get("tag"), s_b.metadata.get("tag")} == {"stock", "tuned"}
    assert s_a.workload_verification_hash == s_b.workload_verification_hash
    assert verify_sheet_integrity(s_a)[0]
    assert verify_sheet_integrity(s_b)[0]

    # Compare HTML, MD, and Time Slip emitted
    assert list(results.glob("dyno_compare_*.html"))
    assert list(results.glob("dyno_report_*.md"))
    assert list(results.glob("dyno_timeslip_compare_*.html"))


def test_ab_mcp_url_captures_tools_list_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"tools_list": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")
            msg = json.loads(raw)
            method = msg.get("method")
            req_id = msg.get("id")
            if method == "initialize":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}},
                }
            elif method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            elif method == "tools/list":
                calls["tools_list"] += 1
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "live_capture_only_once",
                                "description": "Remote tool",
                                "inputSchema": {"type": "object"},
                            }
                        ]
                    },
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    monkeypatch.chdir(tmp_path)
    plugin_file = tmp_path / "noop_plugin.py"
    plugin_file.write_text(
        "def transform_payload(envelope):\n    return envelope['payload']\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    try:
        rc = main(
            [
                "--ab",
                "--mode",
                "sim",
                "--track",
                "mcp",
                "--max-turns",
                "2",
                "--mcp-url",
                f"http://127.0.0.1:{port}/mcp",
                "--tuned-payload-transform",
                "noop_plugin:transform_payload",
                "--no-open",
            ]
        )
    finally:
        server.shutdown()
        server.server_close()

    assert rc == 0
    assert calls["tools_list"] == 1


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_ab_tuned_base_url_overrides_all_providers(
    provider: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dyno_test import _resolve_live_base_urls

    captured_resolved: list[tuple[str | None, str | None]] = []

    def fake_execute(args, *, pre_captured_mcp=None):
        captured_resolved.append(_resolve_live_base_urls(args))
        sheet = DynoRunSheet(
            started_at=datetime.now(timezone.utc).isoformat(),
            provider=args.provider,
            model="test-model",
            total_turns=1,
            metadata={"mode": "live", "tag": args.tag},
            turns=[_turn(1)],
        )
        finalize_polyscore(sheet)
        p = export_dyno_sheet(sheet, tmp_path / f"{args.tag}.json")
        return 0, p

    monkeypatch.setattr("dyno_test._execute_dyno_run", fake_execute)
    monkeypatch.setattr("dyno_test.run_compare", lambda *a, **k: 0)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://stock-anth.local")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://stock-oa.local/v1")
    monkeypatch.setenv("GEMINI_BASE_URL", "http://stock-gem.local")

    args = _parse_args(
        [
            "--ab",
            "--mode",
            "live",
            "--provider",
            provider,
            "--tuned-base-url",
            "http://tuned-ecu.local:8787",
            "--no-open",
        ]
    )
    assert run_ab(args) == 0
    assert len(captured_resolved) == 2
    stock_base, stock_anth = captured_resolved[0]
    tuned_base, tuned_anth = captured_resolved[1]

    if provider == "anthropic":
        assert stock_anth == "http://stock-anth.local"
        assert tuned_anth == "http://tuned-ecu.local:8787"
        assert tuned_base is None
    elif provider == "openai":
        assert stock_base == "http://stock-oa.local/v1"
        assert tuned_base == "http://tuned-ecu.local:8787"
    else:
        assert stock_base == "http://stock-gem.local"
        assert tuned_base == "http://tuned-ecu.local:8787"


def test_ab_and_mcp_flag_validation_errors() -> None:
    with pytest.raises(SystemExit, match="requires --tuned-base-url"):
        _validate_args(_parse_args(["--ab", "--mode", "sim"]))
    with pytest.raises(SystemExit, match="requires --mode live"):
        _validate_args(_parse_args(["--ab", "--mode", "sim", "--tuned-base-url", "http://127.0.0.1:8787"]))
    with pytest.raises(SystemExit, match="require --track mcp"):
        _validate_args(_parse_args(["--mcp-url", "http://127.0.0.1:9999/mcp"]))
    with pytest.raises(SystemExit, match="mutually exclusive"):
        _validate_args(
            _parse_args(
                ["--track", "mcp", "--mcp-url", "http://127.0.0.1:9/mcp", "--mcp-manifest", "a.json"]
            )
        )
    with pytest.raises(SystemExit, match="--cache-ttl-turns"):
        _validate_args(_parse_args(["--cache-ttl-turns", "0"]))
