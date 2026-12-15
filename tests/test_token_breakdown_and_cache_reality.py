from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from dyno_test import _parse_args, _reconcile_token_breakdown, run_dyno
from providers import DEFAULT_MODELS
from telemetry import (
    DynoRunSheet,
    TurnRecord,
    compute_cache_reality_check,
    export_dyno_sheet,
    export_html_dyno_chart,
    export_markdown_report,
    finalize_polyscore,
    load_dyno_sheet,
    verify_sheet_integrity,
)


def _mk_turn(
    turn: int,
    *,
    input_tokens: int = 10_000,
    output_tokens: int = 400,
    cached_input_tokens: int = 0,
    schema_tokens: int = 0,
    tool_return_tokens: int = 0,
    history_tokens: int = 0,
    schema_churn_event: bool = False,
) -> TurnRecord:
    return TurnRecord(
        turn=turn,
        latency_ms=120.0 + turn * 10.0,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
        schema_tokens=schema_tokens,
        tool_return_tokens=tool_return_tokens,
        history_tokens=history_tokens,
        schema_churn_event=schema_churn_event,
        cumulative_cost_usd=0.01 * turn,
        retention_score="4/4",
        invariant_intact=True,
    )


def test_reconcile_token_breakdown_exact_and_proxy_compressed() -> None:
    s, tr, h = _reconcile_token_breakdown(10_000, 3_000, 2_500)
    assert (s, tr, h) == (3_000, 2_500, 4_500)
    assert s + tr + h == 10_000

    # External proxy compressed payload in transit so provider input_tokens < raw_schema + raw_tool
    s2, tr2, h2 = _reconcile_token_breakdown(4_000, 6_000, 2_000)
    assert h2 == 0
    assert s2 == 3_000
    assert tr2 == 1_000
    assert s2 + tr2 + h2 == 4_000

    assert _reconcile_token_breakdown(0, 100, 50) == (0, 0, 0)


def test_mcp_sim_records_source_breakdown_and_renders_plot_and_footnote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    args = _parse_args(
        [
            "--mode",
            "sim",
            "--track",
            "mcp",
            "--max-turns",
            "4",
            "--no-open",
        ]
    )
    assert run_dyno(args) == 0

    results = tmp_path / "results"
    sheet_path = next(results.glob("dyno_sheet_*.json"))
    html_path = next(results.glob("dyno_chart_*.html"))
    md_path = next(results.glob("dyno_report_*.md"))

    sheet = load_dyno_sheet(sheet_path)
    assert len(sheet.turns) == 4
    for t in sheet.turns:
        assert t.schema_tokens > 0
        assert t.schema_tokens + t.tool_return_tokens + t.history_tokens == t.input_tokens
    # Turn 1 has 0 prior tool returns; subsequent turns accumulate tool return tokens
    assert sheet.turns[0].tool_return_tokens == 0
    assert sheet.turns[-1].tool_return_tokens > 0

    html = html_path.read_text(encoding="utf-8")
    assert 'id="dynoSourcePlot"' in html
    assert "client-side estimates reconciled to provider-reported input_tokens" in html
    assert "Cache Reality Check" in html
    assert "Actual recorded run" in html
    assert "crc-table-scroll" in html
    assert "SIMULATED" in html

    md = md_path.read_text(encoding="utf-8")
    assert "Token Source Breakdown" in md
    assert "client-side estimates reconciled to provider-reported `input_tokens`" in md
    assert "Cache Reality Check" in md
    assert "Actual recorded run" in md
    assert "static-prefix" in md.lower() or "static prefix" in md.lower()
    assert "SIMULATED" in md
    assert verify_sheet_integrity(sheet)[0]


def test_legacy_sheet_without_source_breakdown_renders_gracefully(tmp_path: Path) -> None:
    sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="anthropic",
        model="claude-sonnet-5-5",
        total_turns=2,
        metadata={"mode": "live", "track": "sql"},
        turns=[_mk_turn(1), _mk_turn(2)],
    )
    finalize_polyscore(sheet)
    html = export_html_dyno_chart(sheet, tmp_path).read_text(encoding="utf-8")
    assert 'id="dynoSourcePlot"' not in html
    assert "legacy run sheet" in html
    assert "LIVE API" in html


def test_cache_reality_check_anthropic_openai_gemini_and_sim_option_a() -> None:
    # 1. Anthropic claude-sonnet-5-5: 1.25x write, 0.05x read; human TTL + churn resets
    anth_turns = [
        _mk_turn(i, input_tokens=20_000 + i * 2_000, output_tokens=500, schema_churn_event=(i == 4))
        for i in range(1, 7)
    ]
    anth_sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="anthropic",
        model="claude-sonnet-5-5",
        total_turns=6,
        metadata={"mode": "live", "track": "mcp"},
        turns=anth_turns,
    )
    crc_anth = compute_cache_reality_check(anth_sheet, human_ttl_turns=2)
    assert crc_anth["simulated_reference"] is False
    assert crc_anth["churn_resets"] == 1
    assert crc_anth["human_ttl_resets"] >= 1
    assert crc_anth["warm_usd"] < crc_anth["human_usd"] < crc_anth["uncached_usd"]
    assert crc_anth["warm_output_share_pct"] > crc_anth["uncached_output_share_pct"]
    assert "actual_usd" in crc_anth
    assert "prompt_cache_note" in crc_anth

    # 2. OpenAI gpt-6.2-sol crossing >272k long-context cliff
    oa_turns = [
        _mk_turn(1, input_tokens=200_000, output_tokens=1_000),
        _mk_turn(2, input_tokens=300_000, output_tokens=1_000),
    ]
    oa_sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="openai",
        model="gpt-6.2-sol",
        total_turns=2,
        metadata={"mode": "live"},
        turns=oa_turns,
    )
    crc_oa = compute_cache_reality_check(oa_sheet, human_ttl_turns=5)
    assert crc_oa["warm_usd"] < crc_oa["uncached_usd"]

    # 3. Gemini 4 Hydrogen (1.0x cache write)
    gem_sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="gemini",
        model="gemini-4-hydrogen",
        total_turns=3,
        metadata={"mode": "live"},
        turns=[_mk_turn(i, input_tokens=15_000 * i, output_tokens=400) for i in range(1, 4)],
    )
    crc_gem = compute_cache_reality_check(gem_sheet, human_ttl_turns=5)
    assert "gemini-4-hydrogen" in crc_gem["rate_card_label"]
    assert crc_gem["warm_usd"] < crc_gem["uncached_usd"]

    # 4. Simulated Option A: reference rates from DEFAULT_MODELS[reference_provider]
    sim_sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="simulated",
        total_turns=3,
        metadata={"mode": "sim", "reference_provider": "openai"},
        turns=[_mk_turn(i, input_tokens=10_000 * i, output_tokens=300) for i in range(1, 4)],
    )
    crc_sim = compute_cache_reality_check(sim_sheet)
    assert crc_sim["simulated_reference"] is True
    assert crc_sim["model"] == DEFAULT_MODELS["openai"]
    assert f"SIMULATED — reference rates ({DEFAULT_MODELS['openai']})" == crc_sim["rate_card_label"]
    assert crc_sim["warm_usd"] > 0


def test_finalize_polyscore_populates_harness_summary_and_preserves_seal(tmp_path: Path) -> None:
    sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="anthropic",
        model="claude-sonnet-5-5",
        total_turns=3,
        metadata={"mode": "live", "track": "mcp"},
        turns=[_mk_turn(1), _mk_turn(2), _mk_turn(3)],
    )
    finalize_polyscore(sheet)
    assert "latency_summary" in sheet.metadata
    assert "cache_reality_check" in sheet.metadata
    summary = sheet.metadata["summary"]
    assert summary["run_mode"] == "live"
    assert summary["run_mode_badge"] == "LIVE API"
    assert summary["polyscore"] == sheet.polyscore
    assert summary["turns_completed"] == 3
    assert summary["latency"]["median_latency_ms"] > 0
    assert summary["latency"]["p95_latency_ms"] >= summary["latency"]["median_latency_ms"]

    out = export_dyno_sheet(sheet, tmp_path)
    assert verify_sheet_integrity(load_dyno_sheet(out))[0]
    # Markdown report also renders cleanly from finalized sheet
    md = export_markdown_report(sheet, tmp_path).read_text(encoding="utf-8")
    assert "LIVE API" in md
    assert "Median turn latency" in md
