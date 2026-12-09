from __future__ import annotations

import json
from pathlib import Path

import pytest

from telemetry import (
    DynoRunSheet,
    SCORING_VERSION_V2,
    TurnRecord,
    compute_run_integrity_sha256,
    compute_unified_thermal_multiplier,
    finalize_polyscore,
    load_dyno_sheet,
    recompute_scores_from_turns,
    sheet_scoring_version,
    verify_sheet_integrity,
    _refresh_turn_bsfc_flags,
    _turn1_floor_tokens,
    compute_effective_thermal,
)


def _minimal_sheet(
    *,
    inputs: list[int],
    outputs: list[int] | None = None,
    floor: int = 1000,
    scoring_version: str | None = SCORING_VERSION_V2,
) -> DynoRunSheet:
    outputs = outputs or [50] * len(inputs)
    turns = [
        TurnRecord(
            turn=i + 1,
            latency_ms=1.0,
            input_tokens=inp,
            output_tokens=outputs[i],
            cumulative_cost_usd=0.0,
            invariant_intact=True,
            retention_score="100%",
        )
        for i, inp in enumerate(inputs)
    ]
    return DynoRunSheet(
        started_at="t0",
        provider="sim",
        model="simulated",
        total_turns=len(turns),
        turns=turns,
        scoring_version=scoring_version,
        metadata={
            "track": "sql",
            "load": "stage2",
            "raw_turn1_floor_tokens": floor,
            "floor_tokenizer": "test",
        },
    )


def test_v2_thermal_monotonicity_lower_excess_higher_multiplier() -> None:
    floor = 5000
    low = _minimal_sheet(inputs=[floor + 500, floor + 600], floor=floor)
    high = _minimal_sheet(inputs=[floor + 50_000, floor + 60_000], floor=floor)
    m_low = compute_unified_thermal_multiplier(low)
    m_high = compute_unified_thermal_multiplier(high)
    assert m_low > m_high


def test_v2_rambling_output_does_not_improve_thermal() -> None:
    floor = 4000
    tight = _minimal_sheet(inputs=[floor + 2000, floor + 2500], outputs=[40, 45], floor=floor)
    ramble = _minimal_sheet(inputs=[floor + 2000, floor + 2500], outputs=[8000, 9000], floor=floor)
    assert compute_unified_thermal_multiplier(tight) == compute_unified_thermal_multiplier(ramble)


def test_v2_recovery_penalty_never_raises_low_thermal_multiplier() -> None:
    sheet = _minimal_sheet(inputs=[80_000, 90_000], floor=3000)
    base = compute_unified_thermal_multiplier(sheet)
    assert base < 0.55
    sheet.turns[1].repair_attempts = 5
    sheet.turns[1].recovery_tokens = 80_000
    _, eff = compute_effective_thermal(sheet)
    assert eff <= base
    assert eff >= 0.20


def test_integrity_seal_passes_genuine_sheet(tmp_path: Path) -> None:
    sheet = _minimal_sheet(inputs=[8000, 9000, 10_000], floor=6000)
    sheet.workload_verification_hash = "aa13421a3cdf"
    finalize_polyscore(sheet)
    assert sheet.run_integrity_sha256
    ok, errs = verify_sheet_integrity(sheet)
    assert ok, errs
    path = tmp_path / "sheet.json"
    path.write_text(sheet.model_dump_json(indent=2), encoding="utf-8")
    reloaded = load_dyno_sheet(path)
    ok2, errs2 = verify_sheet_integrity(reloaded)
    assert ok2, errs2


def test_integrity_fails_when_polyscore_tampered() -> None:
    sheet = _minimal_sheet(inputs=[8000, 9000], floor=6000)
    finalize_polyscore(sheet)
    sheet.polyscore = int(sheet.polyscore or 0) + 1
    ok, errs = verify_sheet_integrity(sheet)
    assert not ok
    assert any("polyscore" in e or "seal" in e for e in errs)


def test_integrity_fails_when_input_tokens_tampered() -> None:
    sheet = _minimal_sheet(inputs=[8000, 9000], floor=6000)
    finalize_polyscore(sheet)
    sheet.turns[0].input_tokens += 1
    ok, errs = verify_sheet_integrity(sheet)
    assert not ok


def test_legacy_v1_bloat_flags_not_overwritten_on_refresh() -> None:
    sheet = _minimal_sheet(inputs=[30_000, 35_000], floor=5000, scoring_version=None)
    sheet.scoring_version = "1.0"
    for row in sheet.turns:
        row.thermal_bloat = False
    _refresh_turn_bsfc_flags(sheet)
    assert all(not t.thermal_bloat for t in sheet.turns)


def test_v2_bloat_flags_use_excess_context_rule() -> None:
    floor = 5000
    sheet = _minimal_sheet(inputs=[floor + 20_000], floor=floor)
    _refresh_turn_bsfc_flags(sheet)
    assert sheet.turns[0].thermal_bloat is True


def test_scoring_version_compare_banner() -> None:
    from telemetry import scoring_version_compare_banner

    a = _minimal_sheet(inputs=[1000], scoring_version="1.0")
    b = _minimal_sheet(inputs=[1000], scoring_version=SCORING_VERSION_V2)
    banner = scoring_version_compare_banner(a, b)
    assert "mismatch" in banner.lower()


def test_recompute_matches_finalize() -> None:
    sheet = _minimal_sheet(inputs=[7000, 8000, 9500], floor=5500)
    finalize_polyscore(sheet)
    torque, grade, eff, poly = recompute_scores_from_turns(sheet)
    assert torque == sheet.structural_torque
    assert grade == sheet.thermal_grade
    assert eff == round(float(sheet.metadata["effective_thermal_multiplier"]), 4)
    assert poly == sheet.polyscore
    assert compute_run_integrity_sha256(sheet) == sheet.run_integrity_sha256


def test_floor_fallback_legacy_sheet() -> None:
    sheet = _minimal_sheet(inputs=[4200, 5000], floor=999999)
    del sheet.metadata["raw_turn1_floor_tokens"]
    assert _turn1_floor_tokens(sheet) == 4200
    assert sheet_scoring_version(sheet) == "2.0"


def test_finalize_scores_with_v2_when_scoring_version_starts_unset() -> None:
    """New runs must not score as v1.0 while only labeling v2.0 at the end."""
    sheet = _minimal_sheet(inputs=[7000, 8000, 9500], floor=5500, scoring_version=None)
    sheet.scoring_version = None
    finalize_polyscore(sheet)
    ok, errs = verify_sheet_integrity(sheet)
    assert ok, errs
    _, eff = compute_effective_thermal(sheet)
    assert round(eff, 4) == sheet.metadata["effective_thermal_multiplier"]