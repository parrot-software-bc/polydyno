"""Regression: HTML chart + Time Slip exports include overflow-safe layout CSS."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from telemetry import (
    DynoRunSheet,
    TurnRecord,
    export_html_compare_chart,
    export_html_dyno_chart,
    finalize_polyscore,
)
from timeslip import export_compare_timeslip_html, export_timeslip_html

_LONG_MODEL = (
    "anthropic/claude-sonnet-5-5-ultra-long-preview-identifier-"
    "with-no-hyphen-breaks-2026-12-15"
)
_LONG_TAG = "stock_tag_with_an_extremely_long_slug_for_layout_stress_testing"
_LONG_HASH = "a" * 64


def _stress_turn(turn: int, *, live: bool) -> TurnRecord:
    base_in = 4000 + turn * 180
    schema = 1200 + turn * 10
    tool_ret = 800 + turn * 20
    history = max(0, base_in - schema - tool_ret)
    return TurnRecord(
        turn=turn,
        latency_ms=120.0 + turn,
        input_tokens=base_in,
        output_tokens=120 + (turn % 7),
        cached_input_tokens=500 if live and turn > 2 else 0,
        uncached_input_tokens=base_in if live else 0,
        schema_tokens=schema,
        tool_return_tokens=tool_ret,
        history_tokens=history,
        cumulative_cost_usd=round(0.002 * turn, 6),
        invariant_intact=True,
        retention_score="4/4",
    )


def _stress_sheet(*, live: bool, tag: str) -> DynoRunSheet:
    mode = "live" if live else "sim"
    provider = "anthropic" if live else "sim"
    model = _LONG_MODEL if live else "simulated"
    meta = {
        "tag": tag,
        "track": "mcp",
        "load": "stage2",
        "mode": mode,
        "invariant_mode": "verify-commit",
        "anthropic_prompt_cache": live,
    }
    sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        finished_at=datetime.now(timezone.utc).isoformat(),
        provider=provider,
        model=model,
        total_turns=50,
        workload_verification_hash=_LONG_HASH,
        run_integrity_sha256="f" * 64,
        turns=[_stress_turn(i, live=live) for i in range(1, 51)],
        metadata=meta,
    )
    finalize_polyscore(sheet)
    return sheet


def _assert_overflow_css_bundle(html: str, *, chart: bool, timeslip: bool) -> None:
    assert "overflow-x: clip" in html
    assert "min-width: 0" in html
    assert "overflow-wrap: anywhere" in html or "word-break: break-word" in html
    if chart:
        assert "crc-table-scroll" in html or "overflow-x: auto" in html
    if timeslip:
        assert "metrics-table-scroll" in html


def test_all_four_html_exports_include_overflow_guards(tmp_path: Path) -> None:
    live_a = _stress_sheet(live=True, tag=_LONG_TAG)
    live_b = _stress_sheet(live=False, tag=f"{_LONG_TAG}_tuned")

    solo_chart = export_html_dyno_chart(live_a, tmp_path / "solo_chart.html")
    compare_chart = export_html_compare_chart(live_a, live_b, tmp_path / "compare_chart.html")
    solo_slip = export_timeslip_html(
        live_a,
        chart_filename="solo_chart.html",
        results_dir=tmp_path / "solo_timeslip.html",
    )
    compare_slip = export_compare_timeslip_html(
        live_a,
        live_b,
        chart_filename="compare_chart.html",
        results_dir=tmp_path / "compare_timeslip.html",
    )

    solo_chart_html = solo_chart.read_text(encoding="utf-8")
    compare_chart_html = compare_chart.read_text(encoding="utf-8")
    solo_slip_html = solo_slip.read_text(encoding="utf-8")
    compare_slip_html = compare_slip.read_text(encoding="utf-8")

    _assert_overflow_css_bundle(solo_chart_html, chart=True, timeslip=False)
    _assert_overflow_css_bundle(compare_chart_html, chart=True, timeslip=False)
    _assert_overflow_css_bundle(solo_slip_html, chart=False, timeslip=True)
    _assert_overflow_css_bundle(compare_slip_html, chart=False, timeslip=True)

    assert _LONG_MODEL.replace("/", "&#") in solo_chart_html or _LONG_MODEL in solo_chart_html
    assert "MODELED WARM FLOOR" in compare_slip_html
    assert "crc-compare-grid" in compare_chart_html or "autopsy-grid" in compare_chart_html