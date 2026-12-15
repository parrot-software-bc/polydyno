"""Tests for the decoupled 1980s pixelated drag-strip Time Slip front door."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from autopsy import BlackBoxAutopsy
from dyno_test import _parse_args, main, run_compare
from telemetry import DynoRunSheet, TurnRecord, finalize_polyscore
from timeslip import (
    export_compare_timeslip_html,
    export_timeslip_html,
    extract_lane_telemetry,
    find_ghost_sheet,
    format_lane_display_name,
    _fmt_in_out_split_line,
)


def _make_sheet(
    *,
    tag: str | None = None,
    track: str = "mcp",
    load: str = "stage2",
    invariant_mode: str = "baseline",
    tool_protocol: str | None = "json-block",
    schema_churn_mode: str = "off",
    mode: str = "sim",
    model: str = "simulated",
    provider: str = "sim",
    workload_hash: str = "27f168c0468ff14b10ef43b5e59ecbfc5ddb3d1f06059e2efb1763e71493c84a",
    finished_at: str = "2026-12-10T10:00:00+00:00",
    total_turns: int = 50,
    num_turns: int = 10,
    input_per_turn: int = 5000,
    output_per_turn: int = 100,
    latency_per_turn: float = 200.0,
    cost_end: float = 0.1234,
    fail_turn: int | None = None,
    payload_reduction_pct: float | None = None,
) -> DynoRunSheet:
    turns: list[TurnRecord] = []
    for idx in range(1, num_turns + 1):
        intact = fail_turn is None or idx < fail_turn
        turns.append(
            TurnRecord(
                turn=idx,
                latency_ms=latency_per_turn,
                input_tokens=input_per_turn + idx * 100,
                output_tokens=output_per_turn,
                cached_input_tokens=500 if idx > 3 else 0,
                cumulative_cost_usd=round(cost_end * (idx / max(num_turns, 1)), 6),
                retention_score="4/4" if intact else "2/4",
                invariant_intact=intact,
            )
        )
        if not intact:
            break

    metadata: dict[str, Any] = {
        "track": track,
        "load": load,
        "invariant_mode": invariant_mode,
        "tool_protocol": tool_protocol,
        "schema_churn_mode": schema_churn_mode,
        "mode": mode,
        "raw_turn1_floor_tokens": 4480,
        "floor_tokenizer": "tiktoken:cl100k_base",
    }
    if tag is not None:
        metadata["tag"] = tag
    if payload_reduction_pct is not None:
        metadata["payload_transform"] = {
            "reduction_pct": payload_reduction_pct,
            "calls": num_turns,
            "raw_chars": 10000,
            "transformed_chars": int(10000 * (1.0 - payload_reduction_pct / 100.0)),
        }

    autopsy = None
    if fail_turn is not None:
        autopsy = BlackBoxAutopsy(
            drift_turn=fail_turn,
            previous_turn=max(0, fail_turn - 1),
            adversarial_context_noise="forced drift",
            unified_diff="- expected\n+ drifted",
        )

    sheet = DynoRunSheet(
        started_at="2026-12-10T09:59:00+00:00",
        finished_at=finished_at,
        provider=provider,
        model=model,
        total_turns=total_turns,
        turns=turns,
        autopsy=autopsy,
        workload_verification_hash=workload_hash,
        metadata=metadata,
    )
    finalize_polyscore(sheet)
    return sheet


def _extract_embedded_json(html_text: str) -> dict[str, Any]:
    match = re.search(
        r'<script id="timeslip-data" type="application/json">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Embedded timeslip-data JSON payload not found"
    return json.loads(match.group(1))


def test_solo_timeslip_html_self_contained_and_metrics(tmp_path: Path) -> None:
    sheet = _make_sheet(tag="solo_pass", cost_end=0.4567, latency_per_turn=312.5, payload_reduction_pct=28.4)
    chart_name = "dyno_chart_solo_pass_20261213_140000.html"
    out_path = export_timeslip_html(
        sheet,
        chart_filename=chart_name,
        ghost_sheet=None,
        results_dir=tmp_path,
    )

    assert out_path.is_file()
    assert out_path.name.startswith("dyno_timeslip_solo_pass_")
    html = out_path.read_text(encoding="utf-8")

    # Zero external dependencies and zero em dashes anywhere in output
    assert "http://" not in html
    assert "https://" not in html
    assert "\u2014" not in html

    # Exact relative link to full dyno chart
    assert f'href="./{chart_name}"' in html
    assert "OPEN FULL DYNO SHEET -&gt;" in html

    # Embedded payload and core scorecard fields
    data = _extract_embedded_json(html)
    assert data["race_mode"] == "solo"
    assert data["top_lane"] is None
    bot = data["bottom_lane"]
    assert str(bot["polyscore"]) in html
    assert str(bot["structural_torque"]) in html
    assert bot["thermal_grade"] in html
    assert f"{bot['total_tokens']:,}" in html
    assert _fmt_in_out_split_line(bot) in html
    assert f"({bot['out_token_share_pct']:.1f}% of tokens)" in html
    assert "$0.4567" in html
    assert "312.5ms" in html
    assert "28.4% SAVED" in html
    assert "SOLO TEST &amp; TUNE" in html
    assert "receipt-print-bar" in html
    assert "PASS IN PROGRESS // PRINTING TIME SLIP AT FINISH" in html
    assert 'class="track-overlay"' in html
    assert "wall-marker" in html
    assert "burn-hud" in html


def test_lane_display_name_model_tag_and_baseline() -> None:
    assert format_lane_display_name("simulated", "churn") == "simulated (churn)"
    assert format_lane_display_name("simulated", None) == "simulated"
    assert (
        format_lane_display_name("simulated", None, compare_untagged_baseline=True)
        == "simulated (baseline)"
    )
    assert format_lane_display_name("claude-sonnet", None, role="prior") == "PRIOR: claude-sonnet"
    assert format_lane_display_name("claude-sonnet", None, role="current") == "CURRENT: claude-sonnet"


def test_ghost_car_matching_filters_and_renders_deltas(tmp_path: Path) -> None:
    prior_older = _make_sheet(
        tag="prior_old",
        finished_at="2026-12-10T08:00:00+00:00",
        input_per_turn=7500,
        cost_end=0.80,
        latency_per_turn=400.0,
    )
    prior_recent = _make_sheet(
        tag="prior_best",
        finished_at="2026-12-10T09:00:00+00:00",
        input_per_turn=6500,
        cost_end=0.60,
        latency_per_turn=350.0,
    )
    non_comparable_track = _make_sheet(
        tag="wrong_track",
        track="sql",
        tool_protocol=None,
        finished_at="2026-12-10T09:30:00+00:00",
    )
    non_comparable_load = _make_sheet(
        tag="wrong_load",
        load="outlaw",
        finished_at="2026-12-10T09:45:00+00:00",
    )
    current = _make_sheet(
        tag="current_pull",
        finished_at="2026-12-10T10:00:00+00:00",
        input_per_turn=4800,
        cost_end=0.30,
        latency_per_turn=210.0,
    )

    p_old = tmp_path / "dyno_sheet_prior_old_20261210_080000.json"
    p_recent = tmp_path / "dyno_sheet_prior_best_20261210_090000.json"
    p_wrong_track = tmp_path / "dyno_sheet_wrong_track_20261210_093000.json"
    p_wrong_load = tmp_path / "dyno_sheet_wrong_load_20261210_094500.json"
    p_corrupt = tmp_path / "dyno_sheet_corrupt_20261210_095000.json"
    p_current = tmp_path / "dyno_sheet_current_pull_20261210_100000.json"

    p_old.write_text(prior_older.model_dump_json(indent=2), encoding="utf-8")
    p_recent.write_text(prior_recent.model_dump_json(indent=2), encoding="utf-8")
    p_wrong_track.write_text(non_comparable_track.model_dump_json(indent=2), encoding="utf-8")
    p_wrong_load.write_text(non_comparable_load.model_dump_json(indent=2), encoding="utf-8")
    p_corrupt.write_text("{not valid json!!!", encoding="utf-8")
    p_current.write_text(current.model_dump_json(indent=2), encoding="utf-8")

    found = find_ghost_sheet(current, p_current, results_dir=tmp_path)
    assert found is not None
    ghost_sheet, ghost_path = found
    assert ghost_path.resolve() == p_recent.resolve()
    assert ghost_sheet.metadata["tag"] == "prior_best"

    out_path = export_timeslip_html(
        current,
        chart_filename="dyno_chart_current_pull_20261210_100000.html",
        ghost_sheet=ghost_sheet,
        results_dir=tmp_path,
    )
    html = out_path.read_text(encoding="utf-8")
    data = _extract_embedded_json(html)
    assert data["race_mode"] == "ghost"
    assert data["top_lane"]["tag"] == "prior_best"
    assert data["bottom_lane"]["tag"] == "current_pull"
    assert data["top_lane"]["display_name"].startswith("PRIOR: ")
    assert data["bottom_lane"]["display_name"].startswith("CURRENT: ")
    assert "PRIOR: simulated" in html
    assert "CURRENT: simulated" in html
    assert "GHOST CHALLENGE" in html
    assert "SAVED" in html
    assert "FASTER" in html
    assert "\u2014" not in html


def test_compare_timeslip_both_lanes_and_relative_link(tmp_path: Path) -> None:
    sheet_a = _make_sheet(tag="stock", input_per_turn=9000, cost_end=1.0, latency_per_turn=500.0)
    sheet_b = _make_sheet(tag="tuned", input_per_turn=5000, cost_end=0.5, latency_per_turn=250.0)
    compare_chart = "dyno_compare_stock_vs_tuned_20261213_140500.html"

    out_path = export_compare_timeslip_html(
        sheet_a,
        sheet_b,
        chart_filename=compare_chart,
        results_dir=tmp_path,
    )
    assert out_path.is_file()
    assert "stock_vs_tuned" in out_path.name
    html = out_path.read_text(encoding="utf-8")
    assert f'href="./{compare_chart}"' in html
    assert "http://" not in html and "https://" not in html
    assert "\u2014" not in html

    data = _extract_embedded_json(html)
    assert data["race_mode"] == "compare"
    assert data["top_lane"]["tag"] == "stock"
    assert data["bottom_lane"]["tag"] == "tuned"
    assert data["verdict"]["winner"] == "bottom"
    assert "LANE B WINS" in html
    assert "(IN " in html and "| OUT " in html
    assert "OUTPUT TOKENS" in html
    assert "IN / OUT SPLIT" in html
    assert "simulated (stock)" in html
    assert "simulated (tuned)" in html
    top = data["top_lane"]
    bot = data["bottom_lane"]
    out_abs = bot["output_tokens"] - top["output_tokens"]
    assert f"{out_abs:+,} /" in html


def test_timeslip_zero_output_share_no_crash(tmp_path: Path) -> None:
    sheet = _make_sheet(tag="zero_out", num_turns=2, output_per_turn=0, input_per_turn=1200)
    lane = extract_lane_telemetry(sheet)
    assert lane["output_tokens"] == 0
    assert lane["out_token_share_pct"] == 0.0

    solo_html = export_timeslip_html(
        sheet,
        chart_filename="dyno_chart_zero_out.html",
        results_dir=tmp_path,
    ).read_text(encoding="utf-8")
    assert "In: " in solo_html
    assert "Out: 0 (0.0% of tokens)" in solo_html

    sheet_b = _make_sheet(tag="tuned_out", num_turns=2, output_per_turn=50, input_per_turn=900)
    compare_html = export_compare_timeslip_html(
        sheet,
        sheet_b,
        chart_filename="dyno_compare_zero_out.html",
        results_dir=tmp_path,
    ).read_text(encoding="utf-8")
    assert "OUTPUT TOKENS" in compare_html
    assert "Out: 0 (0.0% of tokens)" in compare_html


def test_compare_baseline_when_only_one_lane_tagged(tmp_path: Path) -> None:
    sheet_base = _make_sheet(tag=None, input_per_turn=7000)
    sheet_churn = _make_sheet(tag="churn", input_per_turn=4800)
    out_path = export_compare_timeslip_html(
        sheet_base,
        sheet_churn,
        chart_filename="dyno_compare_baseline_vs_churn.html",
        results_dir=tmp_path,
    )
    data = _extract_embedded_json(out_path.read_text(encoding="utf-8"))
    assert data["top_lane"]["display_name"] == "simulated (baseline)"
    assert data["bottom_lane"]["display_name"] == "simulated (churn)"
    html = out_path.read_text(encoding="utf-8")
    assert "LANE A: simulated (baseline)" in html
    assert "LANE B: simulated (churn)" in html


def test_drift_failure_extraction_and_banner(tmp_path: Path) -> None:
    sheet = _make_sheet(tag="drifted", num_turns=20, fail_turn=15)
    lane = extract_lane_telemetry(sheet)
    assert lane["failed"] is True
    assert lane["first_failure_turn"] == 15

    out_path = export_timeslip_html(
        sheet,
        chart_filename="dyno_chart_drifted.html",
        ghost_sheet=None,
        results_dir=tmp_path,
    )
    html = out_path.read_text(encoding="utf-8")
    assert "DRIFT @ T15" in html
    assert "DRIFT FAULT @ T15" in html
    assert "SOLO PASS COMPLETE" not in html
    assert "BLOWN @ T" in html
    assert "carBadgeBot" in html


def test_legacy_sheet_without_v05_fields_renders_cleanly(tmp_path: Path) -> None:
    legacy_payload = {
        "started_at": "2026-10-25T12:00:00+00:00",
        "finished_at": "2026-10-25T12:01:00+00:00",
        "provider": "openai",
        "model": "gpt-4.1",
        "total_turns": 50,
        "turns": [
            {
                "turn": 1,
                "latency_ms": 420.0,
                "input_tokens": 1200,
                "output_tokens": 200,
                "cumulative_cost_usd": 0.015,
                "retention_score": "5/5",
                "invariant_intact": True,
            },
            {
                "turn": 2,
                "latency_ms": 380.0,
                "input_tokens": 1500,
                "output_tokens": 250,
                "cumulative_cost_usd": 0.032,
                "retention_score": "5/5",
                "invariant_intact": True,
            },
        ],
        "metadata": {"profile": "adversarial"},
    }
    legacy_sheet = DynoRunSheet.model_validate(legacy_payload)
    out_path = export_timeslip_html(
        legacy_sheet,
        chart_filename="dyno_chart_legacy.html",
        results_dir=tmp_path,
    )
    assert out_path.is_file()
    html = out_path.read_text(encoding="utf-8")
    assert "gpt-4.1" in html
    assert "3,150" in html
    assert "$0.0320" in html
    assert "400.0ms" in html
    assert "PAYLOAD TRANSFORM" not in html


def test_cli_flags_and_browser_open_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Flag parsing
    args_default = _parse_args(["--mode", "sim", "--open-chart"])
    assert args_default.open_chart is True
    assert args_default.direct is False
    assert args_default.no_timeslip is False

    args_direct = _parse_args(["--mode", "sim", "--open-chart", "--direct"])
    assert args_direct.direct is True

    args_no_anim = _parse_args(["--mode", "sim", "--open-chart", "--no-anim"])
    assert args_no_anim.direct is True

    args_no_slip = _parse_args(["--mode", "sim", "--open-chart", "--no-timeslip"])
    assert args_no_slip.no_timeslip is True

    args_no_open = _parse_args(["--mode", "sim", "--no-open"])
    assert args_no_open.no_open is True

    # Browser routing via run_compare + main with mocked webbrowser.open
    sheet_a = _make_sheet(tag="a_run", input_per_turn=6000)
    sheet_b = _make_sheet(tag="b_run", input_per_turn=4500)
    p_a = tmp_path / "sheet_a.json"
    p_b = tmp_path / "sheet_b.json"
    p_a.write_text(sheet_a.model_dump_json(), encoding="utf-8")
    p_b.write_text(sheet_b.model_dump_json(), encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    opened: list[str] = []
    monkeypatch.setattr("dyno_test.webbrowser.open", lambda url: opened.append(url) or True)

    # Default --open-chart opens Time Slip
    assert run_compare(str(p_a), str(p_b), open_chart=True) == 0
    assert len(opened) == 1
    assert "dyno_timeslip_compare_" in opened[-1]

    # --direct opens full compare chart directly
    assert main(["--compare", str(p_a), str(p_b), "--open-chart", "--direct"]) == 0
    assert "dyno_compare_" in opened[-1]
    assert "timeslip" not in opened[-1]

    # --no-anim opens full compare chart directly
    assert main(["--compare", str(p_a), str(p_b), "--open-chart", "--no-anim"]) == 0
    assert "dyno_compare_" in opened[-1]
    assert "timeslip" not in opened[-1]

    # --no-timeslip skips emitting Time Slip and opens full compare chart
    before_slips = list((tmp_path / "results").glob("dyno_timeslip_*.html"))
    assert main(["--compare", str(p_a), str(p_b), "--open-chart", "--no-timeslip"]) == 0
    after_slips = list((tmp_path / "results").glob("dyno_timeslip_*.html"))
    assert len(after_slips) == len(before_slips)
    assert "dyno_compare_" in opened[-1]


def test_single_pull_cli_browser_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    opened: list[str] = []
    monkeypatch.setattr("dyno_test.webbrowser.open", lambda url: opened.append(url) or True)

    code = main(["--mode", "sim", "--track", "mcp", "--max-turns", "3", "--open-chart"])
    assert code == 0
    assert "dyno_timeslip_" in opened[-1]

    code = main(["--mode", "sim", "--track", "mcp", "--max-turns", "3", "--open-chart", "--direct"])
    assert code == 0
    assert "dyno_chart_" in opened[-1]
    assert "timeslip" not in opened[-1]

    before_count = len(list((tmp_path / "results").glob("dyno_timeslip_*.html")))
    code = main(["--mode", "sim", "--track", "mcp", "--max-turns", "3", "--open-chart", "--no-timeslip"])
    assert code == 0
    after_count = len(list((tmp_path / "results").glob("dyno_timeslip_*.html")))
    assert after_count == before_count
    assert "dyno_chart_" in opened[-1]


def _clear_headless_browser_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("DISPLAY", "1")


def test_default_interactive_auto_opens_timeslip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _clear_headless_browser_env(monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr("dyno_test.webbrowser.open", lambda url: opened.append(url) or True)

    code = main(["--mode", "sim", "--track", "mcp", "--max-turns", "3"])
    assert code == 0
    assert len(opened) == 1
    assert "dyno_timeslip_" in opened[-1]


def test_no_open_suppresses_browser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _clear_headless_browser_env(monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr("dyno_test.webbrowser.open", lambda url: opened.append(url) or True)

    code = main(["--mode", "sim", "--track", "mcp", "--max-turns", "3", "--no-open"])
    assert code == 0
    assert opened == []


def test_ci_env_suppresses_default_auto_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("CI", "true")
    opened: list[str] = []
    monkeypatch.setattr("dyno_test.webbrowser.open", lambda url: opened.append(url) or True)

    code = main(["--mode", "sim", "--track", "mcp", "--max-turns", "3"])
    assert code == 0
    assert opened == []
