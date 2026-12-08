from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from telemetry import (
    DynoRunSheet,
    TurnRecord,
    export_html_compare_chart,
    export_html_dyno_chart,
    _unique_result_path,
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


def test_compare_chart_aligns_turns_without_python_none_in_js(tmp_path: Path) -> None:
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
    json.loads(re.search(r"const labels = (\[.*?\]);", html, re.S).group(1))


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