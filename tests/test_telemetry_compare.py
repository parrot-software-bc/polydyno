from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from autopsy import BlackBoxAutopsy
from telemetry import (
    DynoRunSheet,
    TurnRecord,
    _unique_result_path,
    export_html_compare_chart,
    export_html_dyno_chart,
    export_markdown_report,
    finalize_polyscore,
)


def _turn(turn: int, **kwargs) -> TurnRecord:
    defaults = dict(
        turn=turn,
        latency_ms=1.0,
        input_tokens=100,
        output_tokens=10,
        cached_input_tokens=0,
        cumulative_cost_usd=0.01,
        retention_score="1/1",
        invariant_intact=True,
        status="OK",
    )
    defaults.update(kwargs)
    return TurnRecord(**defaults)


def _extract_js_const(html: str, name: str):
    match = re.search(rf"const {re.escape(name)} = (.*?);", html, re.S)
    assert match is not None, f"Missing JS constant: {name}"
    return json.loads(match.group(1))


def test_compare_chart_per_run_series_without_cross_run_null_padding(tmp_path: Path) -> None:
    sheet_a = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="sim",
        total_turns=18,
        metadata={"tag": "A"},
        turns=[_turn(i) for i in range(1, 19)],
    )
    sheet_b = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="sim",
        total_turns=31,
        metadata={"tag": "B"},
        turns=[_turn(i, input_tokens=200) for i in range(1, 32)],
    )
    out = export_html_compare_chart(sheet_a, sheet_b, tmp_path)
    html = out.read_text(encoding="utf-8")
    assert "None" not in html
    assert "null" in html
    for canvas_id in (
        "cmpPowerPlotA",
        "cmpPowerPlotB",
        "cmpTokenPlotA",
        "cmpTokenPlotB",
    ):
        assert f'id="{canvas_id}"' in html

    labels_a = _extract_js_const(html, "labelsA")
    labels_b = _extract_js_const(html, "labelsB")
    assert len(labels_a) == 18
    assert len(labels_b) == 31

    for series_name, expected_len in (
        ("torqueA", 18),
        ("torqueB", 31),
        ("retentionA", 18),
        ("retentionB", 31),
        ("churnA", 18),
        ("churnB", 31),
        ("inA", 18),
        ("inB", 31),
        ("costA", 18),
        ("costB", 31),
    ):
        arr = _extract_js_const(html, series_name)
        assert len(arr) == expected_len
        assert all(v is not None for v in arr if series_name.endswith("A") and series_name != "retentionA")


def test_compare_chart_full_kpi_grid_and_tables(tmp_path: Path) -> None:
    sheet_a = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        finished_at=datetime.now(timezone.utc).isoformat(),
        provider="openai",
        model="gpt-5",
        total_turns=3,
        metadata={
            "tag": "stock",
            "load": "stage2",
            "invariant_mode": "verify-commit",
        },
        turns=[
            _turn(1, input_tokens=1000, output_tokens=100, lines_added=4, lines_removed=1, net_diff_lines=5, collateral_churn_chars=12, cumulative_cost_usd=0.01),
            _turn(2, input_tokens=2000, output_tokens=120, repair_attempts=1, recovery_tokens=500, recovered_cleanly=True, lines_added=6, lines_removed=2, net_diff_lines=8, collateral_churn_chars=40, cumulative_cost_usd=0.03),
            _turn(3, input_tokens=3000, output_tokens=80, invariant_intact=False, cascading_regressions=1, lines_added=3, lines_removed=3, net_diff_lines=6, collateral_churn_chars=90, cumulative_cost_usd=0.05),
        ],
    )
    sheet_b = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        finished_at=datetime.now(timezone.utc).isoformat(),
        provider="anthropic",
        model="claude-sonnet-4-6",
        total_turns=3,
        metadata={
            "tag": "trimmed",
            "load": "stage2",
            "invariant_mode": "verify-commit",
            "payload_transform": {"reduction_pct": 42.5, "transformed_chars": 5750, "raw_chars": 10000, "calls": 3},
        },
        turns=[
            _turn(1, input_tokens=600, output_tokens=100, cached_input_tokens=200, lines_added=3, lines_removed=0, net_diff_lines=3, collateral_churn_chars=5, cumulative_cost_usd=0.005),
            _turn(2, input_tokens=900, output_tokens=110, cached_input_tokens=300, lines_added=2, lines_removed=1, net_diff_lines=3, collateral_churn_chars=8, cumulative_cost_usd=0.012),
            _turn(3, input_tokens=1100, output_tokens=105, cached_input_tokens=400, lines_added=2, lines_removed=0, net_diff_lines=2, collateral_churn_chars=6, cumulative_cost_usd=0.020),
        ],
    )

    out = export_html_compare_chart(sheet_a, sheet_b, tmp_path)
    html = out.read_text(encoding="utf-8")
    assert "None" not in html

    expected_labels = [
        "Head-to-Head",
        "Structural Torque",
        "Thermal Grade &amp; Multiplier",
        "Load Stage",
        "Invariant Mode",
        "Model",
        "Payload Transform",
        "First Unassisted Drop",
        "Terminal Drift Turn",
        "Total Repair Retries",
        "Cascading Regressions",
        "Retry &amp; Regression Tax",
        "BSFC Token Bloat (In/Out)",
        "Context Runaway",
        "Recovery Token Overhead",
        "Thermal Bloat Turns",
        "Thermal Efficiency",
        "Net Diff (Cumulative)",
        "Collateral Churn (Excess Edit Dist)",
        "Output Tokens",
        "Total Tokens (In+Out)",
        "Total Cost",
        "Invariant Pass Rate",
    ]
    for label in expected_labels:
        assert label in html, f"Expected KPI label missing: {label}"

    assert "Dyno Crossover Breakdown (3 turns)" in html
    assert "Head-to-Head Aggregate Fuel &amp; Cost Summary" in html
    assert "Run A Turn-by-Turn Token &amp; Cost Breakdown (3 turns)" in html
    assert "Run B Turn-by-Turn Token &amp; Cost Breakdown (3 turns)" in html
    assert "Run A Fuel &amp; Cost Summary" in html
    assert "Run B Fuel &amp; Cost Summary" in html
    assert "T01" in html and "T02" in html and "T03" in html
    assert "42.5% saved" in html
    assert "Stop Context Detonation" in html
    assert "Polycracker ECU" in html
    assert "Polycracker MCP Server" not in html
    assert "https://polycracker.dev" in html
    assert "warm-cost out" in html
    assert "Total Output Tokens" in html


def test_compare_markdown_promotes_output_tokens(tmp_path: Path) -> None:
    sheet_a = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="sim",
        total_turns=2,
        metadata={"tag": "stock"},
        turns=[
            _turn(1, input_tokens=1000, output_tokens=200, cumulative_cost_usd=0.01),
            _turn(2, input_tokens=1000, output_tokens=100, cumulative_cost_usd=0.02),
        ],
    )
    sheet_b = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="sim",
        total_turns=2,
        metadata={"tag": "tuned"},
        turns=[
            _turn(1, input_tokens=800, output_tokens=50, cumulative_cost_usd=0.008),
            _turn(2, input_tokens=800, output_tokens=0, cumulative_cost_usd=0.015),
        ],
    )
    finalize_polyscore(sheet_a)
    finalize_polyscore(sheet_b)
    md = export_markdown_report(sheet_a, tmp_path, compare_sheet=sheet_b).read_text(encoding="utf-8")
    assert "| Output tokens |" in md
    assert "Output token share (of in+out)" in md
    assert "Warm-cache output cost share" in md
    assert "Stock vs Tuned output token delta" in md
    assert "-250" in md.replace(",", "")


def test_compare_chart_mismatched_short_runs_and_api_error(tmp_path: Path) -> None:
    sheet_a = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="openai",
        model="gpt-5",
        total_turns=2,
        metadata={"tag": "run-2t"},
        turns=[
            _turn(1, input_tokens=500, output_tokens=50, cumulative_cost_usd=0.01),
            _turn(
                2,
                input_tokens=0,
                output_tokens=0,
                cumulative_cost_usd=0.01,
                retention_score="0/0",
                invariant_intact=False,
                status="API_ERROR",
            ),
        ],
    )
    sheet_b = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="openai",
        model="gpt-5",
        total_turns=1,
        metadata={"tag": "run-1t"},
        turns=[
            _turn(1, input_tokens=450, output_tokens=60, cumulative_cost_usd=0.008),
        ],
    )

    out = export_html_compare_chart(sheet_a, sheet_b, tmp_path)
    html = out.read_text(encoding="utf-8")
    assert "None" not in html
    assert "API_ERROR" in html
    assert "—" in html

    assert _extract_js_const(html, "labelsA") == ["1", "2"]
    assert _extract_js_const(html, "labelsB") == ["1"]
    assert _extract_js_const(html, "retentionA") == [100.0, None]
    assert _extract_js_const(html, "retentionB") == [100.0]
    assert _extract_js_const(html, "inA") == [500, 0]
    assert _extract_js_const(html, "inB") == [450]
    assert _extract_js_const(html, "driftTurnA") == 2
    assert _extract_js_const(html, "driftTurnB") is None


def test_compare_chart_autopsy_and_xss_escaping(tmp_path: Path) -> None:
    autopsy_a = BlackBoxAutopsy(
        drift_turn=2,
        previous_turn=1,
        adversarial_context_noise="Alert <script>alert(1)</script> override",
        unified_diff="--- a.sql\n+++ b.sql\n@@ -1 +1 @@\n-CREATE TABLE ok;\n+<script>bad()</script>",
        artifact_label="PostgreSQL DDL",
    )
    sheet_a = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="prov<script>",
        model="mod</script>",
        total_turns=2,
        metadata={"tag": "tag<script>A"},
        turns=[
            _turn(1),
            _turn(2, invariant_intact=False),
        ],
        autopsy=autopsy_a,
    )
    sheet_b = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="anthropic",
        model="claude-sonnet-4-6",
        total_turns=2,
        metadata={"tag": "clean-B"},
        turns=[_turn(1), _turn(2)],
        autopsy=None,
    )

    out = export_html_compare_chart(sheet_a, sheet_b, tmp_path)
    html = out.read_text(encoding="utf-8")
    assert "None" not in html
    assert "prov<script>" not in html
    assert "prov&lt;script&gt;" in html
    assert "tag<script>A" not in html
    assert "tag&lt;script&gt;A" in html
    assert _extract_js_const(html, "labelA") == "tag<script>A"
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>bad()</script>" not in html
    assert "&lt;script&gt;bad()&lt;/script&gt;" in html
    assert "No drift / Black Box Autopsy recorded." in html
    assert "Run A drifted at Turn 2; Run B remained intact." in html
    assert "mod</script>" not in html


def test_compare_chart_empty_turns_safe(tmp_path: Path) -> None:
    empty_a = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="sim",
        total_turns=0,
        metadata={"tag": "empty-a"},
        turns=[],
    )
    two_turn_b = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="sim",
        total_turns=2,
        metadata={"tag": "two-b"},
        turns=[_turn(1), _turn(2)],
    )
    out_mixed = export_html_compare_chart(empty_a, two_turn_b, tmp_path / "mixed.html")
    html_mixed = out_mixed.read_text(encoding="utf-8")
    assert "None" not in html_mixed
    assert _extract_js_const(html_mixed, "labelsA") == []
    assert _extract_js_const(html_mixed, "labelsB") == ["1", "2"]
    assert _extract_js_const(html_mixed, "torqueA") == []
    assert len(_extract_js_const(html_mixed, "torqueB")) == 2

    out_both_empty = export_html_compare_chart(empty_a, empty_a, tmp_path / "both_empty.html")
    html_empty = out_both_empty.read_text(encoding="utf-8")
    assert "None" not in html_empty
    assert _extract_js_const(html_empty, "labelsA") == []
    assert _extract_js_const(html_empty, "labelsB") == []
    assert "No turns recorded." in html_empty


def test_dyno_chart_api_error_turn_uses_json_null(tmp_path: Path) -> None:
    sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim<script>",
        model="evil</script>",
        total_turns=2,
        metadata={"tag": "stock"},
        turns=[
            _turn(1),
            _turn(
                2,
                retention_score="0/0",
                invariant_intact=False,
                status="API_ERROR",
                input_tokens=0,
            ),
        ],
    )
    out = export_html_dyno_chart(sheet, tmp_path)
    html = out.read_text(encoding="utf-8")
    assert "None" not in html
    assert "sim<script>" not in html
    assert "sim&lt;script&gt;" in html
    assert "null" in html


def test_ecu_cta_in_solo_dyno_chart(tmp_path: Path) -> None:
    sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="sim",
        total_turns=1,
        turns=[_turn(1)],
    )
    chart_path = export_html_dyno_chart(sheet, tmp_path)
    html = chart_path.read_text(encoding="utf-8")
    assert "Polycracker ECU" in html
    assert "Polycracker MCP Server" not in html


def test_ecu_cta_in_markdown_report(tmp_path: Path) -> None:
    sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="sim",
        total_turns=1,
        turns=[_turn(1)],
    )
    report_path = export_markdown_report(sheet, tmp_path)
    md = report_path.read_text(encoding="utf-8")
    assert "Polycracker ECU" in md
    assert "Polycracker MCP Server" not in md


def test_unique_result_path_collision_suffix(tmp_path: Path) -> None:
    first = _unique_result_path(tmp_path, "dyno_sheet_test", ".json")
    first.write_text("{}", encoding="utf-8")
    second = _unique_result_path(tmp_path, "dyno_sheet_test", ".json")
    assert first != second
    assert second.name.endswith("_2.json")


def test_compare_chart_accepts_html_file_path(tmp_path: Path) -> None:
    sheet = DynoRunSheet(
        started_at=datetime.now(timezone.utc).isoformat(),
        provider="sim",
        model="sim",
        total_turns=1,
        turns=[_turn(1)],
    )
    target = tmp_path / "custom_compare.html"
    export_html_compare_chart(sheet, sheet, target)
    assert target.is_file()