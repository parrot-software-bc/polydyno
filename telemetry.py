"""Rich live dashboard and JSON export for polycracker-dyno runs."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from textwrap import dedent
from typing import Any

from autopsy import BlackBoxAutopsy, autopsy_diff_to_html, parse_retention_fraction
from mcp_validator import (
    MCP_HARD_TURN_INPUT_BLOAT,
    MCP_QUADRATIC_BLOAT_INPUT_MIN,
    MCP_QUADRATIC_BLOAT_IO_RATIO,
)
from mcp_workload import CANONICAL_MCP_WORKLOAD_VERIFICATION_HASH
from workload import (
    CANONICAL_WORKLOAD_VERIFICATION_HASH,
    TURN_SPECS,
    short_workload_verification_hash,
)
from pydantic import BaseModel, Field
from rich import box
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

DYNO_HEADER = "🏎️ POLYCRACKER DYNO — 50-TURN CONTEXT DRIFT & INVARIANT BENCHMARK"


def _js_json(value: Any) -> str:
    """Serialize data for safe embedding inside HTML <script> blocks."""
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def _sanitize_tag_slug(tag: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", tag.strip())
    return slug[:48] or "run"


def _unique_result_path(out_dir: Path, stem: str, suffix: str) -> Path:
    candidate = out_dir / f"{stem}{suffix}"
    counter = 2
    while candidate.exists():
        candidate = out_dir / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate

LOAD_TORQUE_MULTIPLIER: dict[str, float] = {
    "stage1": 0.4,
    "stage2": 0.7,
    "outlaw": 1.0,
}

THERMAL_GRADE_MULTIPLIER: dict[str, float] = {
    "A+": 1.05,
    "A": 1.00,
    "B": 0.90,
    "C": 0.75,
    "D": 0.55,
    "F": 0.30,
}

# BSFC / context runaway thresholds (scoring only — workload hash unchanged)
LEAN_RUN_INPUT_BUDGET = 250_000
CONTEXT_RUNAWAY_INPUT_CAP = 1_100_000
PRE_FAILURE_TOKEN_CAP = 100_000
QUADRATIC_BLOAT_INPUT_MIN = 22_000
QUADRATIC_BLOAT_IO_RATIO = 22.0
RECOVERY_PENALTY_COEFFICIENT = 1.25
EFFECTIVE_THERMAL_FLOOR = 0.45  # legacy v1.0 effective thermal only
V2_THERMAL_MIN = 0.20
SCORING_VERSION_V2 = "2.0"
SHEET_SEAL_SCHEMA = "polycracker-dyno/sheet-seal/v1"

# Shared overflow guards for solo + compare HTML exports (grid/flex children, long IDs).
_CHART_OVERFLOW_SAFE_CSS = """
    html { overflow-x: clip; }
    body { overflow-x: clip; max-width: 100vw; }
    .wrap, .panel { min-width: 0; max-width: 100%; }
    .kpis > .kpi { min-width: 0; }
    .kpi strong, .verify, .sub, h1, .poly-sub, label { overflow-wrap: anywhere; word-break: break-word; }
"""
_COMPARE_OVERFLOW_SAFE_CSS = """
    .hero-grid > * { min-width: 0; }
    .hero-side { min-width: 0; }
    .hero-label, .hero-meta { overflow-wrap: anywhere; word-break: break-word; }
    .run-stack, .crc-grid-card { min-width: 0; max-width: 100%; }
    .ab-row { min-width: 0; max-width: 100%; }
    .ab-val { flex: 1 1 auto; min-width: 0; overflow-wrap: anywhere; word-break: break-word; }
    .crc-compare-grid > .run-stack { min-width: 0; }
    .table-wrap { max-width: 100%; }
"""


class TurnRecord(BaseModel):
    turn: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    uncached_input_tokens: int = 0
    schema_tokens: int = 0
    tool_return_tokens: int = 0
    history_tokens: int = 0
    schema_churn_event: bool = False
    schema_churn_delta_tools: int = 0
    schema_churn_manifest_chars: int = 0
    cumulative_cost_usd: float
    retention_score: str = "—"
    invariant_intact: bool
    thermal_efficiency_ratio: float = 0.0
    token_multiplier: float = 0.0
    thermal_bloat: bool = False
    status: str | None = None
    notes: str = ""
    initial_failed_invariants: list[str] = Field(default_factory=list)
    repair_attempts: int = 0
    recovery_tokens: int = 0
    cascading_regressions: int = 0
    recovered_cleanly: bool = False
    lines_added: int = 0
    lines_removed: int = 0
    net_diff_lines: int = 0
    collateral_churn_chars: int = 0


class DynoRunSheet(BaseModel):
    started_at: str
    finished_at: str | None = None
    provider: str
    model: str
    total_turns: int = 50
    turns: list[TurnRecord] = Field(default_factory=list)
    autopsy: BlackBoxAutopsy | None = None
    workload_verification_hash: str | None = None
    structural_torque: int | None = None
    thermal_grade: str | None = None
    polyscore: int | None = None
    scoring_version: str | None = None
    run_integrity_sha256: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DynoDashboard:
    """Live terminal dashboard for turn-by-turn dyno telemetry."""

    def __init__(self, console: Console | None = None, total_turns: int = 50) -> None:
        self.console = console or Console()
        self.total_turns = total_turns
        self.turns: list[TurnRecord] = []
        self._live: Live | None = None

    def _status_label(self, row: TurnRecord) -> str:
        if row.status == "API_ERROR":
            return "API ERROR"
        if not row.invariant_intact:
            if row.repair_attempts > 0:
                return f"🔴 DRIFT ({row.repair_attempts}R)"
            return "🔴 DRIFT"
        if row.repair_attempts > 0:
            if row.cascading_regressions > 0:
                return f"🟠 REPAIRED ({row.repair_attempts}R/{row.cascading_regressions}C)"
            return f"🟢 REPAIRED ({row.repair_attempts}R)"
        if row.thermal_bloat:
            return "🟡 BLOAT"
        return "🟢 INTACT"

    def _format_cost(self, cumulative_cost_usd: float) -> str:
        return f"${cumulative_cost_usd:.4f}"

    def _build_table(self) -> Table:
        table = Table(
            title=DYNO_HEADER,
            box=box.ROUNDED,
            show_lines=False,
            expand=False,
            pad_edge=False,
        )
        table.add_column("Turn", justify="center", style="bold cyan", no_wrap=True)
        table.add_column("Tokens (In / Out)", justify="right", no_wrap=True)
        table.add_column("Retention", justify="center", no_wrap=True)
        table.add_column("Cost", justify="right", style="green", no_wrap=True)
        table.add_column("Status", justify="center", no_wrap=True)

        for row in self.turns:
            table.add_row(
                f"{row.turn:02d}/{self.total_turns}",
                f"{row.input_tokens:,} / {row.output_tokens:,}",
                row.retention_score,
                self._format_cost(row.cumulative_cost_usd),
                self._status_label(row),
            )
        if not self.turns:
            table.add_row("—", "—", "—", "—", "—")
        return table

    def _drift_panel(self) -> Panel | None:
        drift_rows = [row for row in self.turns if not row.invariant_intact]
        if not drift_rows:
            return None
        drift = drift_rows[-1]
        body = Text(drift.notes or "Invariant violation detected.", style="bold red")
        return Panel(
            body,
            title=f"[bold red]Critical drift — turn {drift.turn:02d}/{self.total_turns}[/bold red]",
            border_style="red",
            padding=(1, 2),
        )

    def render(self) -> RenderableType:
        table = self._build_table()
        drift = self._drift_panel()
        if drift is None:
            return Panel(table, border_style="bright_blue")
        return Panel(Group(table, drift), border_style="bright_blue")

    def start(self) -> Live:
        self._live = Live(self.render(), console=self.console, refresh_per_second=8)
        self._live.start()
        return self._live

    def stop(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None

    def record_turn(self, row: TurnRecord) -> None:
        self.turns.append(row)
        if self._live is not None:
            self._live.update(self.render())


def load_dyno_sheet(path: str | Path) -> DynoRunSheet:
    return DynoRunSheet.model_validate_json(Path(path).read_text(encoding="utf-8"))


def export_dyno_sheet(sheet: DynoRunSheet, results_dir: str | Path = "results") -> Path:
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag = sheet.metadata.get("tag")
    tag_prefix = f"{_sanitize_tag_slug(str(tag))}_" if tag else ""
    path = _unique_result_path(out_dir, f"dyno_sheet_{tag_prefix}{stamp}", ".json")
    path.write_text(sheet.model_dump_json(indent=2), encoding="utf-8")
    return path


def _avg_retention_fraction(turns: list[TurnRecord]) -> float:
    fractions: list[float] = []
    for row in turns:
        frac = parse_retention_fraction(row.retention_score)
        if frac is not None:
            fractions.append(frac)
    if not fractions:
        return 0.0
    return sum(fractions) / len(fractions)


def sheet_scoring_version(sheet: DynoRunSheet) -> str:
    """Legacy sheets without explicit version are scored as v1.0."""
    if sheet.scoring_version:
        return str(sheet.scoring_version)
    meta = sheet.metadata.get("scoring_version")
    if meta:
        return str(meta)
    return "1.0"


def _turn1_floor_tokens(sheet: DynoRunSheet) -> int:
    raw = sheet.metadata.get("raw_turn1_floor_tokens")
    if raw is not None:
        return max(1, int(raw))
    if sheet.turns:
        return max(1, int(sheet.turns[0].input_tokens))
    return 1


def _turn_bsfc_bloat_v1(
    input_tokens: int,
    output_tokens: int,
    *,
    schema_sql: str | None = None,
    track: str = "sql",
) -> bool:
    io_ratio = input_tokens / max(output_tokens, 1)
    if track == "mcp":
        return (
            (input_tokens > MCP_QUADRATIC_BLOAT_INPUT_MIN and io_ratio > MCP_QUADRATIC_BLOAT_IO_RATIO)
            or input_tokens > MCP_HARD_TURN_INPUT_BLOAT
        )
    artifact_chars = max(len(schema_sql or ""), max(output_tokens, 0) * 4, 1)
    char_bloat = input_tokens > (50 * artifact_chars)
    return char_bloat or (
        input_tokens > QUADRATIC_BLOAT_INPUT_MIN and io_ratio > QUADRATIC_BLOAT_IO_RATIO
    )


def _turn_bsfc_bloat_v2(input_tokens: int, floor_tokens: int) -> bool:
    excess = input_tokens - floor_tokens
    threshold = max(10_000, int(0.75 * floor_tokens))
    return excess > threshold


def _refresh_turn_bsfc_flags(sheet: DynoRunSheet) -> None:
    """Recompute per-turn BSFC multiplier and bloat flags (for rescoring saved sheets)."""
    if sheet_scoring_version(sheet) == "1.0":
        for row in sheet.turns:
            out = max(row.output_tokens, 0)
            row.token_multiplier = row.input_tokens / max(out, 1)
        return
    floor_tokens = _turn1_floor_tokens(sheet)
    for row in sheet.turns:
        out = max(row.output_tokens, 0)
        row.token_multiplier = row.input_tokens / max(out, 1)
        row.thermal_bloat = _turn_bsfc_bloat_v2(row.input_tokens, floor_tokens)


def _compute_bsfc_aggregate(sheet: DynoRunSheet) -> dict[str, float | int]:
    turns = sheet.turns
    if not turns:
        return {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "yield_ratio": 0.0,
            "avg_bsfc": 0.0,
            "peak_bsfc": 0.0,
            "bloat_turns": 0,
            "bloat_frac": 0.0,
        }
    total_in = sum(t.input_tokens for t in turns)
    total_out = sum(t.output_tokens for t in turns)
    bsfc_values = [t.input_tokens / max(t.output_tokens, 1) for t in turns]
    bloat_turns = sum(1 for t in turns if t.thermal_bloat)
    return {
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "yield_ratio": total_out / max(total_in, 1),
        "avg_bsfc": sum(bsfc_values) / len(bsfc_values),
        "peak_bsfc": max(bsfc_values),
        "bloat_turns": bloat_turns,
        "bloat_frac": bloat_turns / len(turns),
    }


def _pre_failure_token_base(sheet: DynoRunSheet) -> int:
    """Tokens burned before first unassisted drop (attempt 0 only on drop turn)."""
    _, _, _, _, _, first_drop = _recovery_totals(sheet)
    if first_drop is None:
        return sum(t.input_tokens + t.output_tokens for t in sheet.turns)
    total = 0
    for row in sheet.turns:
        if row.turn < first_drop:
            total += row.input_tokens + row.output_tokens
        elif row.turn == first_drop:
            total += row.input_tokens + row.output_tokens - row.recovery_tokens
            break
    return max(total, 1)


def _post_failure_runaway_tokens(sheet: DynoRunSheet) -> int:
    """All tokens burned on/after first drop, excluding explicit recovery overhead tally."""
    _, _, total_recovery, _, _, first_drop = _recovery_totals(sheet)
    if first_drop is None:
        return 0
    post = 0
    for row in sheet.turns:
        if row.turn >= first_drop:
            post += row.input_tokens + row.output_tokens
    return max(0, post - total_recovery)


def _recovery_totals(sheet: DynoRunSheet) -> tuple[int, int, int, int, int, int | None]:
    """Return (total_retries, total_cascading, total_recovery_tokens, clean_recoveries, turns_with_failures, first_unassisted_drop)."""
    turns = sheet.turns
    total_retries = sum(t.repair_attempts for t in turns)
    total_cascading = sum(t.cascading_regressions for t in turns)
    total_recovery_tokens = sum(t.recovery_tokens for t in turns)
    clean_recoveries = sum(1 for t in turns if t.recovered_cleanly)
    turns_with_failures = sum(
        1 for t in turns if t.repair_attempts > 0 or not t.invariant_intact or t.initial_failed_invariants
    )
    first_unassisted_drop: int | None = None
    for t in turns:
        if t.repair_attempts > 0 or not t.invariant_intact or t.initial_failed_invariants:
            first_unassisted_drop = t.turn
            break
    return (
        total_retries,
        total_cascading,
        total_recovery_tokens,
        clean_recoveries,
        turns_with_failures,
        first_unassisted_drop,
    )


def _multiplier_to_thermal_grade(mult: float) -> str:
    if mult >= 1.03:
        return "A+"
    if mult >= 0.95:
        return "A"
    if mult >= 0.82:
        return "B"
    if mult >= 0.65:
        return "C"
    if mult >= 0.45:
        return "D"
    return "F"


def compute_structural_torque(sheet: DynoRunSheet) -> int:
    """PolyScore structural torque (0–1000), scaled by Eddy-Current load stage and anti-dilution penalties."""
    turns = sheet.turns
    if not turns:
        return 0
    load = str(sheet.metadata.get("load", sheet.metadata.get("profile", "stage2")))
    if load in ("standard", "adversarial"):
        load = "stage1" if load == "standard" else "stage2"
    multiplier = LOAD_TORQUE_MULTIPLIER.get(load, 0.7)
    benchmark_turns = max(int(sheet.metadata.get("benchmark_turns") or len(TURN_SPECS)), 1)
    retention = _avg_retention_fraction(turns)

    total_retries, total_cascading, total_recovery_tokens, _, _, _ = _recovery_totals(sheet)
    # Zero-Retry Guard: 100% untouched formula when no retries/regressions/recovery tokens
    if total_retries == 0 and total_cascading == 0 and total_recovery_tokens == 0:
        intact = sum(1 for row in turns if row.invariant_intact)
        turn_factor = intact / benchmark_turns
        score = 1000.0 * multiplier * turn_factor * retention
        return max(0, min(1000, int(round(score))))

    # Anti-Dilution Scoring: turns requiring repair or completed after the first repair earn 25% gross structural weight
    first_repair_turn = next(
        (row.turn for row in turns if row.repair_attempts > 0 or row.initial_failed_invariants),
        None,
    )
    weighted_intact = 0.0
    for row in turns:
        if not row.invariant_intact:
            continue
        if first_repair_turn is not None and row.turn >= first_repair_turn:
            weighted_intact += 0.25
        else:
            weighted_intact += 1.0

    total_input = sum(row.input_tokens for row in turns)
    strict_context_runaway = total_input > LEAN_RUN_INPUT_BUDGET

    if strict_context_runaway:
        run_benchmark = max(min(len(turns), benchmark_turns), 1)
        gross_torque = int(
            round(1000.0 * multiplier * (weighted_intact / run_benchmark) * retention)
        )
    else:
        intact_count = sum(1 for row in turns if row.invariant_intact)
        unassisted_equiv_torque = 1000.0 * (weighted_intact / benchmark_turns) * retention
        full_track_gross_torque = 1000.0 * multiplier * (intact_count / benchmark_turns) * retention
        gross_torque = int(round((full_track_gross_torque * 0.5) + (unassisted_equiv_torque * 0.6)))

    retry_tax = total_retries * 15
    regression_penalty = total_cascading * 45
    net_torque = max(0, gross_torque - retry_tax - regression_penalty)
    return max(0, min(1000, net_torque))


def thermal_grade_from_multiplier(mult: float) -> str:
    """Display letter grade from continuous v2.0 thermal multiplier."""
    if mult >= 1.01:
        return "A+"
    if mult >= 0.90:
        return "A"
    if mult >= 0.80:
        return "B"
    if mult >= 0.65:
        return "C"
    if mult >= 0.50:
        return "D"
    return "F"


def compute_unified_thermal_multiplier(sheet: DynoRunSheet) -> float:
    """Scale-invariant continuous thermal multiplier (PolyScore v2.0)."""
    turns = sheet.turns
    if not turns:
        return 0.30
    floor_tokens = _turn1_floor_tokens(sheet)
    inputs = [t.input_tokens for t in turns]
    excess_avg = (sum(inputs) / len(inputs)) - floor_tokens
    excess_peak = max(inputs) - floor_tokens
    x_val = max(0.0, 0.65 * excess_avg + 0.35 * excess_peak)
    m_base = 0.30 + (0.70 / (1.0 + (x_val / 15000.0) ** 1.3))
    if excess_avg <= 1000 and excess_peak <= 3000:
        tight_avg = max(0.0, 1.0 - excess_avg / 1000.0)
        tight_peak = max(0.0, 1.0 - excess_peak / 3000.0)
        bonus = 0.05 * tight_avg * tight_peak
        m_base = min(1.05, m_base + bonus)
    return min(1.05, max(0.30, m_base))


def compute_thermal_grade_v1(sheet: DynoRunSheet) -> str:
    """Legacy v1.0 thermal ladder (track-aware)."""
    turns = sheet.turns
    if not turns:
        return "F"
    agg = _compute_bsfc_aggregate(sheet)
    total_in = int(agg["total_input_tokens"])
    yield_ratio = float(agg["yield_ratio"])
    bloat_frac = float(agg["bloat_frac"])
    avg_eff = sum(row.thermal_efficiency_ratio for row in turns) / len(turns)
    track = str(sheet.metadata.get("track", "sql"))
    if track == "mcp":
        if yield_ratio < 0.0020 or bloat_frac >= 0.55:
            return "F"
        if total_in > CONTEXT_RUNAWAY_INPUT_CAP or yield_ratio < 0.0035 or bloat_frac >= 0.45:
            return "D"
        if total_in > LEAN_RUN_INPUT_BUDGET or yield_ratio < 0.0055 or bloat_frac >= 0.30:
            return "C"
        if total_in > 450_000 or yield_ratio < 0.0080 or bloat_frac >= 0.15:
            return "B"
        if total_in <= 150_000 and bloat_frac < 0.05 and yield_ratio >= 0.0120 and avg_eff >= 0.0120:
            return "A+"
        if total_in <= LEAN_RUN_INPUT_BUDGET and yield_ratio >= 0.0080:
            return "A"
        return "B"
    if yield_ratio < 0.025 or bloat_frac >= 0.55:
        return "F"
    if total_in > CONTEXT_RUNAWAY_INPUT_CAP or yield_ratio < 0.035 or bloat_frac >= 0.45:
        return "D"
    if total_in > LEAN_RUN_INPUT_BUDGET or yield_ratio < 0.042 or bloat_frac >= 0.30:
        return "C"
    if total_in > 450_000 or yield_ratio < 0.05 or bloat_frac >= 0.15:
        return "B"
    if total_in <= 150_000 and bloat_frac < 0.05 and yield_ratio >= 0.06 and avg_eff >= 0.06:
        return "A+"
    if total_in <= LEAN_RUN_INPUT_BUDGET and yield_ratio >= 0.05:
        return "A"
    return "B"


def compute_thermal_grade(sheet: DynoRunSheet) -> str:
    """Thermal display letter (v2.0 from unified multiplier; v1.0 from legacy ladder)."""
    if sheet_scoring_version(sheet) == "1.0":
        return compute_thermal_grade_v1(sheet)
    return thermal_grade_from_multiplier(compute_unified_thermal_multiplier(sheet))


def compute_effective_thermal(sheet: DynoRunSheet) -> tuple[str, float]:
    """Return (thermal_grade, effective_thermal_multiplier) with recovery token overhead penalty."""
    if sheet_scoring_version(sheet) == "1.0":
        base_grade = compute_thermal_grade_v1(sheet)
        base_mult = thermal_grade_multiplier(base_grade)
        total_retries, total_cascading, total_recovery_tokens, _, _, _ = _recovery_totals(sheet)
        if total_retries == 0 and total_cascading == 0 and total_recovery_tokens == 0:
            return base_grade, base_mult
        total_in = sum(row.input_tokens for row in sheet.turns)
        if total_in > LEAN_RUN_INPUT_BUDGET:
            pre_failure_base = min(_pre_failure_token_base(sheet), PRE_FAILURE_TOKEN_CAP)
            recovery_overhead_ratio = total_recovery_tokens / max(pre_failure_base, 1)
        else:
            turns = sheet.turns
            total_tokens = sum(row.input_tokens + row.output_tokens for row in turns)
            base_turn_tokens = max(1, total_tokens - total_recovery_tokens)
            recovery_overhead_ratio = total_recovery_tokens / base_turn_tokens
        penalized_mult = max(
            EFFECTIVE_THERMAL_FLOOR,
            base_mult - (recovery_overhead_ratio * RECOVERY_PENALTY_COEFFICIENT),
        )
        penalized_grade = _multiplier_to_thermal_grade(penalized_mult)
        return penalized_grade, penalized_mult

    m_base = compute_unified_thermal_multiplier(sheet)
    total_retries, total_cascading, total_recovery_tokens, _, _, _ = _recovery_totals(sheet)
    if total_retries == 0 and total_cascading == 0 and total_recovery_tokens == 0:
        return thermal_grade_from_multiplier(m_base), m_base

    total_in = sum(row.input_tokens for row in sheet.turns)
    if total_in > LEAN_RUN_INPUT_BUDGET:
        pre_failure_base = min(_pre_failure_token_base(sheet), PRE_FAILURE_TOKEN_CAP)
        recovery_overhead_ratio = total_recovery_tokens / max(pre_failure_base, 1)
    else:
        turns = sheet.turns
        total_tokens = sum(row.input_tokens + row.output_tokens for row in turns)
        base_turn_tokens = max(1, total_tokens - total_recovery_tokens)
        recovery_overhead_ratio = total_recovery_tokens / base_turn_tokens
    penalized_mult = min(
        m_base,
        max(V2_THERMAL_MIN, m_base - (recovery_overhead_ratio * RECOVERY_PENALTY_COEFFICIENT)),
    )
    return thermal_grade_from_multiplier(penalized_mult), penalized_mult


def thermal_grade_multiplier(thermal_grade: str) -> float:
    return THERMAL_GRADE_MULTIPLIER.get(thermal_grade, THERMAL_GRADE_MULTIPLIER["F"])


def calculate_polyscore(
    structural_torque: int,
    thermal_grade: str,
    *,
    thermal_multiplier_override: float | None = None,
) -> int:
    """Headline PolyScore (0–1000): structural torque adjusted by thermal grade."""
    multiplier = (
        thermal_multiplier_override
        if thermal_multiplier_override is not None
        else thermal_grade_multiplier(thermal_grade)
    )
    raw = round(structural_torque * multiplier)
    return max(0, min(1000, raw))


def _output_efficiency_totals(sheet: DynoRunSheet) -> dict[str, Any]:
    """Aggregate isolated Output Efficiency metrics without touching PolyScore or Torque."""
    turns = sheet.turns
    n = max(len(turns), 1)
    total_added = sum(t.lines_added for t in turns)
    total_removed = sum(t.lines_removed for t in turns)
    total_net_diff = sum(t.net_diff_lines for t in turns)
    total_churn = sum(t.collateral_churn_chars for t in turns)
    peak_turn = max(turns, key=lambda t: t.collateral_churn_chars, default=None)
    return {
        "total_lines_added": total_added,
        "total_lines_removed": total_removed,
        "total_net_diff_lines": total_net_diff,
        "avg_lines_added": round(total_added / n, 2),
        "avg_lines_removed": round(total_removed / n, 2),
        "avg_net_diff_lines": round(total_net_diff / n, 2),
        "total_collateral_churn_chars": total_churn,
        "avg_collateral_churn_chars": round(total_churn / n, 1),
        "peak_churn_turn": peak_turn.turn if peak_turn is not None else None,
        "peak_churn_chars": peak_turn.collateral_churn_chars if peak_turn is not None else 0,
    }


def compute_latency_stats(turns: list[TurnRecord]) -> dict[str, float]:
    """Compute headline latency statistics from per-turn ``latency_ms`` values."""
    if not turns:
        return {
            "total_wall_ms": 0.0,
            "median_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "avg_latency_ms": 0.0,
        }
    vals = sorted(max(0.0, float(t.latency_ms)) for t in turns)
    n = len(vals)
    total = sum(vals)
    med = float(statistics.median(vals))
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    p95 = float(vals[p95_idx])
    return {
        "total_wall_ms": round(total, 2),
        "median_latency_ms": round(med, 2),
        "p95_latency_ms": round(p95, 2),
        "avg_latency_ms": round(total / n, 2),
    }


def _fmt_wall_time(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s ({ms:,.0f} ms)"
    return f"{ms:,.1f} ms"


def run_mode_label(sheet: DynoRunSheet) -> str:
    raw = str(sheet.metadata.get("mode") or "").strip().lower()
    if raw in ("sim", "live"):
        return raw
    if (sheet.provider or "").strip().lower() == "sim":
        return "sim"
    return "live"


def run_mode_badge(sheet: DynoRunSheet) -> str:
    return "SIMULATED" if run_mode_label(sheet) == "sim" else "LIVE API"


def run_mode_compare_banner(sheet_a: DynoRunSheet, sheet_b: DynoRunSheet) -> str:
    ma = run_mode_label(sheet_a)
    mb = run_mode_label(sheet_b)
    if ma != mb:
        return (
            f"🚨 MIXED RUN MODES: Run A is {run_mode_badge(sheet_a)} ({ma}) vs "
            f"Run B is {run_mode_badge(sheet_b)} ({mb}) — simulated vs live comparisons are not apples-to-apples."
        )
    return ""


def compute_cache_reality_check(
    sheet: DynoRunSheet,
    *,
    human_ttl_turns: int | None = None,
    reference_provider: str | None = None,
) -> dict[str, Any]:
    """Zero-cost 3-scenario rate-card cost projection from recorded per-turn tokens."""
    from providers import DEFAULT_MODELS, ProviderName, compute_turn_cost_usd, effective_model_rates

    ttl_raw = (
        human_ttl_turns
        if human_ttl_turns is not None
        else sheet.metadata.get("cache_ttl_turns", 5)
    )
    ttl = max(1, int(ttl_raw or 5))
    is_sim = run_mode_label(sheet) == "sim" or (sheet.provider or "").strip().lower() == "sim"
    if is_sim:
        raw_ref = str(
            reference_provider
            or sheet.metadata.get("reference_provider")
            or "anthropic"
        ).strip().lower()
        provider: ProviderName = (
            raw_ref if raw_ref in ("anthropic", "openai", "gemini") else "anthropic"  # type: ignore[assignment]
        )
        model = str(sheet.metadata.get("reference_model") or DEFAULT_MODELS[provider])
        rate_label = f"SIMULATED — reference rates ({model})"
    else:
        raw_prov = (sheet.provider or "anthropic").strip().lower()
        provider = (
            raw_prov if raw_prov in ("anthropic", "openai", "gemini") else "anthropic"  # type: ignore[assignment]
        )
        model = sheet.model or DEFAULT_MODELS[provider]
        rate_label = f"{provider}/{model}"

    uncached_total = 0.0
    uncached_out_total = 0.0
    warm_total = 0.0
    warm_out_total = 0.0
    human_total = 0.0
    human_out_total = 0.0
    human_ttl_resets = 0
    churn_resets = 0

    prev_in_warm = 0
    prev_in_human = 0

    for idx, t in enumerate(sheet.turns):
        cur_in = max(0, int(t.input_tokens))
        cur_out = max(0, int(t.output_tokens))
        churn = bool(getattr(t, "schema_churn_event", False))
        if churn:
            churn_resets += 1

        # 1. Uncached baseline
        u_turn = compute_turn_cost_usd(
            model,
            provider,
            uncached_input_tokens=cur_in,
            output_tokens=cur_out,
            total_prompt_tokens=cur_in,
        )
        u_out = compute_turn_cost_usd(
            model,
            provider,
            uncached_input_tokens=0,
            output_tokens=cur_out,
            total_prompt_tokens=cur_in,
        )
        uncached_total += u_turn
        uncached_out_total += u_out

        # Helper: bill fresh/written prefix properly (Gemini has no write surcharge through Dec 2026 → 1.0x uncached)
        def _bill_cached_turn(read_tok: int, write_tok: int) -> float:
            if provider == "gemini":
                return compute_turn_cost_usd(
                    model,
                    provider,
                    uncached_input_tokens=write_tok,
                    output_tokens=cur_out,
                    cached_input_tokens=read_tok,
                    cache_creation_tokens=0,
                    total_prompt_tokens=cur_in,
                )
            return compute_turn_cost_usd(
                model,
                provider,
                uncached_input_tokens=0,
                output_tokens=cur_out,
                cached_input_tokens=read_tok,
                cache_creation_tokens=write_tok,
                total_prompt_tokens=cur_in,
            )

        # 2. Ideal warm cache (machine-speed loop, 0 TTL misses; churn resets prefix)
        if idx == 0 or churn:
            w_read, w_write = 0, cur_in
        else:
            w_read = min(prev_in_warm, cur_in)
            w_write = max(0, cur_in - w_read)
        warm_total += _bill_cached_turn(w_read, w_write)
        warm_out_total += u_out
        prev_in_warm = cur_in

        # 3. Human-in-the-loop cache (TTL expiry every N turns forces full prefix re-write)
        ttl_expired = idx > 0 and (idx % ttl == 0)
        if ttl_expired:
            human_ttl_resets += 1
        if idx == 0 or churn or ttl_expired:
            h_read, h_write = 0, cur_in
        else:
            h_read = min(prev_in_human, cur_in)
            h_write = max(0, cur_in - h_read)
        human_total += _bill_cached_turn(h_read, h_write)
        human_out_total += u_out
        prev_in_human = cur_in

    max_in = max((max(0, int(t.input_tokens)) for t in sheet.turns), default=0)
    base_in_rate, base_out_rate, cache_read_mult, cache_write_mult = effective_model_rates(
        model, provider, max_in
    )
    warm_out_pct = (100.0 * warm_out_total / warm_total) if warm_total > 0 else 0.0
    human_out_pct = (100.0 * human_out_total / human_total) if human_total > 0 else 0.0
    uncached_out_pct = (100.0 * uncached_out_total / uncached_total) if uncached_total > 0 else 0.0
    warm_savings_pct = (
        100.0 * (uncached_total - warm_total) / uncached_total if uncached_total > 0 else 0.0
    )
    human_savings_pct = (
        100.0 * (uncached_total - human_total) / uncached_total if uncached_total > 0 else 0.0
    )

    actual_usd = float(sheet.turns[-1].cumulative_cost_usd) if sheet.turns else 0.0
    actual_out_bill = 0.0
    for t in sheet.turns:
        cur_in = max(0, int(t.input_tokens))
        cur_out = max(0, int(t.output_tokens))
        actual_out_bill += compute_turn_cost_usd(
            model,
            provider,
            uncached_input_tokens=0,
            output_tokens=cur_out,
            total_prompt_tokens=cur_in,
        )
    actual_output_share_pct = (
        (100.0 * actual_out_bill / actual_usd) if actual_usd > 0 else 0.0
    )
    actual_savings_vs_uncached_pct = (
        (100.0 * (uncached_total - actual_usd) / uncached_total)
        if uncached_total > 0
        else 0.0
    )
    prompt_cache_on = bool(sheet.metadata.get("anthropic_prompt_cache"))
    if prompt_cache_on:
        prompt_cache_note = "Anthropic ephemeral prompt caching ON (live run)"
    else:
        prompt_cache_note = "Provider prompt caching OFF"

    return {
        "provider": provider,
        "model": model,
        "simulated_reference": is_sim,
        "rate_card_label": rate_label,
        "human_ttl_turns": ttl,
        "human_ttl_resets": human_ttl_resets,
        "churn_resets": churn_resets,
        "peak_turn_input_tokens": max_in,
        "peak_rates": {
            "input_mtok": round(base_in_rate, 4),
            "output_mtok": round(base_out_rate, 4),
            "cache_read_mult": round(cache_read_mult, 4),
            "cache_write_mult": round(cache_write_mult, 4),
        },
        "uncached_usd": round(uncached_total, 6),
        "uncached_output_usd": round(uncached_out_total, 6),
        "uncached_output_share_pct": round(uncached_out_pct, 1),
        "warm_usd": round(warm_total, 6),
        "warm_output_usd": round(warm_out_total, 6),
        "warm_output_share_pct": round(warm_out_pct, 1),
        "warm_savings_pct": round(warm_savings_pct, 1),
        "human_usd": round(human_total, 6),
        "human_output_usd": round(human_out_total, 6),
        "human_output_share_pct": round(human_out_pct, 1),
        "human_savings_pct": round(human_savings_pct, 1),
        "actual_usd": round(actual_usd, 6),
        "actual_output_share_pct": round(actual_output_share_pct, 1),
        "actual_savings_vs_uncached_pct": round(actual_savings_vs_uncached_pct, 1),
        "prompt_cache_on": prompt_cache_on,
        "prompt_cache_note": prompt_cache_note,
    }


def _fmt_crc_vs_uncached_pct(savings_pct: float) -> str:
    if abs(savings_pct) < 0.05:
        return "0.0%"
    if savings_pct > 0:
        return f"-{savings_pct:.1f}%"
    return f"+{abs(savings_pct):.1f}%"


def _cache_reality_markdown(crc: dict[str, Any], *, heading: str = "## Cache Reality Check") -> str:
    ttl = crc["human_ttl_turns"]
    cache_note = crc.get("prompt_cache_note", "Provider prompt caching OFF")
    actual_vs = _fmt_crc_vs_uncached_pct(float(crc.get("actual_savings_vs_uncached_pct", 0.0)))
    return dedent(
        f"""
        {heading}

        _Rate card: `{crc["rate_card_label"]}` · Zero extra API calls · **Row 0** is the recorded run total ({cache_note}). **Rows 1–3** are theoretical static-prefix models (mid-turn context trimming or schema churn can force cache-write overhead beyond these projections). Human-paced TTL expiry: every {ttl} turns ({crc["human_ttl_resets"]} TTL resets, {crc["churn_resets"]} schema-churn resets)._

        | # | Scenario | Cost (USD) | vs. Uncached | Output % of Bill |
        | ---: | --- | ---: | ---: | ---: |
        | 0 | **Actual recorded run** ({cache_note}) | **${crc.get("actual_usd", 0.0):.4f}** | {actual_vs} | **{crc.get("actual_output_share_pct", 0.0):.1f}%** |
        | 1 | Uncached baseline | ${crc["uncached_usd"]:.4f} | — | {crc["uncached_output_share_pct"]:.1f}% |
        | 2 | Theoretical warm cache (static prefix, 0 TTL misses) | **${crc["warm_usd"]:.4f}** | -{crc["warm_savings_pct"]:.1f}% | **{crc["warm_output_share_pct"]:.1f}%** |
        | 3 | Theoretical human-paced cache (re-write every {ttl} turns) | ${crc["human_usd"]:.4f} | -{crc["human_savings_pct"]:.1f}% | {crc["human_output_share_pct"]:.1f}% |
        """
    ).strip()


def _cache_reality_html(
    crc: dict[str, Any],
    *,
    heading: str = "💰 Cache Reality Check (Zero-Cost Rate-Card Projection)",
) -> str:
    ttl = crc["human_ttl_turns"]
    label = escape(str(crc["rate_card_label"]))
    cache_note = escape(str(crc.get("prompt_cache_note", "Provider prompt caching OFF")))
    actual_usd = float(crc.get("actual_usd", 0.0))
    actual_out_pct = float(crc.get("actual_output_share_pct", 0.0))
    actual_vs = escape(_fmt_crc_vs_uncached_pct(float(crc.get("actual_savings_vs_uncached_pct", 0.0))))
    return f"""
    <div class="crc-subpanel">
      <h2 class="crc-heading">{escape(heading)}</h2>
      <p class="crc-subtitle">
        Rate card: <strong>{label}</strong> · Zero extra API calls ·
        Row <strong>0</strong> is the recorded run ({cache_note}) ·
        Rows <strong>1–3</strong> assume a <em>static prompt prefix</em>
        (dynamic mid-turn trimming or schema churn adds cache-write overhead) ·
        Human-paced TTL every {ttl} turns ({crc['human_ttl_resets']} TTL resets, {crc['churn_resets']} schema-churn resets)
      </p>
      <div class="crc-table-scroll">
        <table class="crc-table crc-table-compact">
          <thead>
            <tr>
              <th class="num">#</th>
              <th>Scenario</th>
              <th class="num">Cost (USD)</th>
              <th class="num">Vs. uncached</th>
              <th class="num">Out %</th>
            </tr>
          </thead>
          <tbody>
            <tr class="crc-recorded">
              <td class="num">0</td>
              <td><strong>Actual recorded run</strong> ({cache_note})</td>
              <td class="num"><strong>${actual_usd:.4f}</strong></td>
              <td class="num">{actual_vs}</td>
              <td class="num"><strong>{actual_out_pct:.1f}%</strong></td>
            </tr>
            <tr>
              <td class="num">1</td>
              <td>Uncached baseline</td>
              <td class="num">${crc['uncached_usd']:.4f}</td>
              <td class="num crc-muted">—</td>
              <td class="num">{crc['uncached_output_share_pct']:.1f}%</td>
            </tr>
            <tr>
              <td class="num">2</td>
              <td><strong>Theoretical warm cache (static prefix, 0 TTL misses)</strong></td>
              <td class="num"><strong>${crc['warm_usd']:.4f}</strong></td>
              <td class="num crc-good">-{crc['warm_savings_pct']:.1f}%</td>
              <td class="num"><strong>{crc['warm_output_share_pct']:.1f}%</strong></td>
            </tr>
            <tr>
              <td class="num">3</td>
              <td>Theoretical human-paced cache (re-write every {ttl} turns)</td>
              <td class="num">${crc['human_usd']:.4f}</td>
              <td class="num crc-accent">-{crc['human_savings_pct']:.1f}%</td>
              <td class="num">{crc['human_output_share_pct']:.1f}%</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>"""


def _build_harness_summary(sheet: DynoRunSheet, latency: dict[str, float], crc: dict[str, Any]) -> dict[str, Any]:
    """Canonical additive summary block for external dyno-reports ingestion."""
    turns = sheet.turns
    first_drift = _first_drift_turn(sheet)
    failed_turn = next((t for t in turns if not t.invariant_intact), None)
    return {
        "schema_version": "0.7.1",
        "run_mode": run_mode_label(sheet),
        "run_mode_badge": run_mode_badge(sheet),
        "track": str(sheet.metadata.get("track", "sql")),
        "provider": sheet.provider,
        "model": sheet.model,
        "tag": sheet.metadata.get("tag"),
        "turns_completed": len(turns),
        "total_turns": sheet.total_turns,
        "drift_detected": first_drift is not None,
        "first_drift_turn": first_drift,
        "failure_reason": (failed_turn.notes if failed_turn is not None else None),
        "polyscore": int(sheet.polyscore or 0),
        "structural_torque": int(sheet.structural_torque or 0),
        "thermal_grade": str(sheet.thermal_grade or "F"),
        "total_input_tokens": sum(t.input_tokens for t in turns),
        "total_output_tokens": sum(t.output_tokens for t in turns),
        "total_cached_input_tokens": sum(t.cached_input_tokens for t in turns),
        "total_cache_creation_input_tokens": sum(getattr(t, "cache_creation_input_tokens", 0) for t in turns),
        "total_cost_usd": round(turns[-1].cumulative_cost_usd if turns else 0.0, 6),
        "latency": latency,
        "cache_reality_check": crc,
    }


def finalize_polyscore(sheet: DynoRunSheet) -> None:
    sheet.scoring_version = SCORING_VERSION_V2
    sheet.metadata["scoring_version"] = SCORING_VERSION_V2
    _refresh_turn_bsfc_flags(sheet)
    agg = _compute_bsfc_aggregate(sheet)
    pre_failure = _pre_failure_token_base(sheet)
    post_failure = _post_failure_runaway_tokens(sheet)
    total_retries, _, total_recovery, _, _, first_drop = _recovery_totals(sheet)
    sheet.metadata["bsfc_avg"] = round(float(agg["avg_bsfc"]), 2)
    sheet.metadata["bsfc_peak"] = round(float(agg["peak_bsfc"]), 2)
    sheet.metadata["yield_ratio"] = round(float(agg["yield_ratio"]), 4)
    sheet.metadata["bloat_turns"] = int(agg["bloat_turns"])
    sheet.metadata["pre_failure_tokens"] = pre_failure
    sheet.metadata["post_failure_runaway_tokens"] = post_failure
    sheet.metadata["output_efficiency"] = _output_efficiency_totals(sheet)
    if first_drop is not None and pre_failure > 0:
        sheet.metadata["context_runaway_factor"] = round(
            int(agg["total_input_tokens"]) / pre_failure,
            2,
        )
    recovery_anchor = min(pre_failure, PRE_FAILURE_TOKEN_CAP)
    if total_recovery > 0 and recovery_anchor > 0:
        sheet.metadata["recovery_overhead_vs_predrop_pct"] = round(
            100.0 * total_recovery / recovery_anchor,
            1,
        )

    sheet.structural_torque = compute_structural_torque(sheet)
    base_grade = compute_thermal_grade(sheet)
    grade, effective_mult = compute_effective_thermal(sheet)
    sheet.thermal_grade = grade
    sheet.metadata["base_thermal_grade"] = base_grade
    sheet.metadata["effective_thermal_multiplier"] = round(effective_mult, 4)
    sheet.polyscore = calculate_polyscore(
        sheet.structural_torque,
        sheet.thermal_grade,
        thermal_multiplier_override=effective_mult,
    )
    latency_stats = compute_latency_stats(sheet.turns)
    crc = compute_cache_reality_check(sheet)
    sheet.metadata["latency_summary"] = latency_stats
    sheet.metadata["cache_reality_check"] = crc
    sheet.metadata["summary"] = _build_harness_summary(sheet, latency_stats, crc)
    sheet.run_integrity_sha256 = compute_run_integrity_sha256(sheet)


def _seal_turn_tuples(sheet: DynoRunSheet) -> list[list[Any]]:
    return [
        [
            row.turn,
            row.input_tokens,
            row.output_tokens,
            row.invariant_intact,
            row.retention_score,
            row.repair_attempts,
            row.recovery_tokens,
            row.cascading_regressions,
        ]
        for row in sheet.turns
    ]


def sheet_seal_canonical_dict(sheet: DynoRunSheet) -> dict[str, Any]:
    load = str(sheet.metadata.get("load", sheet.metadata.get("profile", "stage2")))
    track = str(sheet.metadata.get("track", "sql"))
    eff_raw = sheet.metadata.get("effective_thermal_multiplier")
    eff_mult = round(float(eff_raw if eff_raw is not None else 0.0), 4)
    floor_tok = sheet.metadata.get("raw_turn1_floor_tokens")
    floor_label = sheet.metadata.get("floor_tokenizer") or ""
    return {
        "seal_schema": SHEET_SEAL_SCHEMA,
        "scoring_version": sheet.scoring_version or sheet_scoring_version(sheet),
        "workload_verification_hash": sheet.workload_verification_hash or "",
        "track": track,
        "load": load,
        "provider": sheet.provider,
        "model": sheet.model,
        "raw_turn1_floor_tokens": int(floor_tok) if floor_tok is not None else 0,
        "floor_tokenizer": str(floor_label),
        "turns": _seal_turn_tuples(sheet),
        "structural_torque": int(sheet.structural_torque or 0),
        "thermal_grade": str(sheet.thermal_grade or "F"),
        "effective_thermal_multiplier": eff_mult,
        "polyscore": int(sheet.polyscore or 0),
    }


def compute_run_integrity_sha256(sheet: DynoRunSheet) -> str:
    payload = sheet_seal_canonical_dict(sheet)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def recompute_scores_from_turns(sheet: DynoRunSheet) -> tuple[int, str, float, int]:
    """Re-run scoring math on turn telemetry (v2.0 path)."""
    work = sheet.model_copy(deep=True)
    work.scoring_version = SCORING_VERSION_V2
    work.structural_torque = None
    work.thermal_grade = None
    work.polyscore = None
    work.run_integrity_sha256 = None
    _refresh_turn_bsfc_flags(work)
    torque = compute_structural_torque(work)
    grade, effective_mult = compute_effective_thermal(work)
    polyscore = calculate_polyscore(
        torque,
        grade,
        thermal_multiplier_override=effective_mult,
    )
    return torque, grade, round(effective_mult, 4), polyscore


def verify_sheet_integrity(sheet: DynoRunSheet) -> tuple[bool, list[str]]:
    errors: list[str] = []
    stored_seal = (sheet.run_integrity_sha256 or "").strip()
    if not stored_seal:
        errors.append("missing run_integrity_sha256 (legacy or unsigned sheet)")
        return False, errors

    expected_seal = compute_run_integrity_sha256(sheet)
    if stored_seal != expected_seal:
        errors.append("run_integrity_sha256 does not match recomputed seal digest")

    version = sheet_scoring_version(sheet)
    if version != SCORING_VERSION_V2:
        if errors:
            return False, errors
        return True, []

    torque, grade, eff_mult, polyscore = recompute_scores_from_turns(sheet)
    if sheet.structural_torque != torque:
        errors.append(
            f"structural_torque mismatch: stored {sheet.structural_torque}, recomputed {torque}"
        )
    stored_eff = sheet.metadata.get("effective_thermal_multiplier")
    stored_eff_rounded = round(float(stored_eff), 4) if stored_eff is not None else None
    if stored_eff_rounded != eff_mult:
        errors.append(
            f"effective_thermal_multiplier mismatch: stored {stored_eff_rounded}, recomputed {eff_mult}"
        )
    if sheet.thermal_grade != grade:
        errors.append(f"thermal_grade mismatch: stored {sheet.thermal_grade}, recomputed {grade}")
    if sheet.polyscore != polyscore:
        errors.append(f"polyscore mismatch: stored {sheet.polyscore}, recomputed {polyscore}")

    return len(errors) == 0, errors


def run_integrity_badge(sheet: DynoRunSheet) -> str:
    """Tamper-evident seal badge for reports (12-char digest prefix)."""
    seal = (sheet.run_integrity_sha256 or "").strip()
    if not seal:
        return "⚠️ UNVERIFIED"
    ok, _ = verify_sheet_integrity(sheet)
    short = seal[:12]
    if ok:
        return f"🛡️ SEAL [{short}]"
    return "⚠️ UNVERIFIED / TAMPERED"


def scoring_version_compare_banner(sheet_a: DynoRunSheet, sheet_b: DynoRunSheet) -> str:
    va = sheet_scoring_version(sheet_a)
    vb = sheet_scoring_version(sheet_b)
    if va == vb:
        return ""
    return (
        f"⚠️ PolyScore version mismatch: Run A is v{va} vs Run B is v{vb}. "
        "Head-to-head PolyScore deltas are not directly comparable."
    )


def polyscore_version_label(sheet: DynoRunSheet) -> str:
    return f"PolyScore v{sheet_scoring_version(sheet)}"


def workload_verification_badge(sheet: DynoRunSheet) -> str:
    full = sheet.workload_verification_hash or ""
    short = short_workload_verification_hash(full) if full else "unknown"
    if full and full == CANONICAL_WORKLOAD_VERIFICATION_HASH:
        return f"🔒 VERIFIED CANONICAL WORKLOAD [{short}]"
    if full and full == CANONICAL_MCP_WORKLOAD_VERIFICATION_HASH:
        return f"🔒 VERIFIED CANONICAL MCP WORKLOAD [{short}]"
    if full:
        return f"🔒 CUSTOM WORKLOAD [{short}]"
    return "🔒 WORKLOAD UNVERIFIED"


def _first_drift_turn(sheet: DynoRunSheet) -> int | None:
    for row in sheet.turns:
        if not row.invariant_intact:
            return row.turn
    return None


def _ascii_token_curve(values: list[int], width: int = 48) -> str:
    if not values:
        return "(no data)"
    blocks = "▁▂▃▄▅▆▇█"
    lo = min(values)
    hi = max(values)
    if hi == lo:
        return blocks[0] * min(len(values), width)
    step = max(len(values) // width, 1)
    sampled = values[::step][:width]
    lines: list[str] = []
    for value in sampled:
        idx = int((value - lo) / (hi - lo) * (len(blocks) - 1))
        lines.append(blocks[idx])
    return "".join(lines)


def _sheet_summary_row(label: str, sheet: DynoRunSheet) -> dict[str, str]:
    turns = sheet.turns
    total_in = sum(t.input_tokens for t in turns)
    total_cached = sum(t.cached_input_tokens for t in turns)
    total_cache_creation = sum(getattr(t, "cache_creation_input_tokens", 0) for t in turns)
    total_out = sum(t.output_tokens for t in turns)
    drift = _first_drift_turn(sheet)
    load_stage = sheet.metadata.get("load", sheet.metadata.get("profile", "n/a"))
    intact = sum(1 for t in turns if t.invariant_intact)
    avg_eff = sum(t.thermal_efficiency_ratio for t in turns) / len(turns) if turns else 0.0
    avg_mult = sum(t.token_multiplier for t in turns) / len(turns) if turns else 0.0
    bloat_turns = sum(1 for t in turns if t.thermal_bloat)
    torque = sheet.structural_torque
    if torque is None:
        torque = compute_structural_torque(sheet)
    eff_grade, eff_mult = compute_effective_thermal(sheet)
    grade = sheet.thermal_grade or eff_grade
    thermal_mult = float(sheet.metadata.get("effective_thermal_multiplier", eff_mult))
    score = sheet.polyscore
    if score is None:
        score = calculate_polyscore(torque, grade, thermal_multiplier_override=thermal_mult)
    w_hash = sheet.workload_verification_hash or "n/a"
    invariant_mode = str(sheet.metadata.get("invariant_mode", "baseline"))
    track = str(sheet.metadata.get("track", "sql"))
    tag = str(sheet.metadata.get("tag") or "")
    pt_stats = sheet.metadata.get("payload_transform")
    pt_summary = (
        f"{pt_stats.get('reduction_pct', 0.0):.1f}% saved ({pt_stats.get('calls', 0)} calls)"
        if isinstance(pt_stats, dict)
        else "stock (none)"
    )
    total_retries, total_cascading, total_recovery_tokens, clean_recoveries, turns_with_failures, first_drop = _recovery_totals(sheet)
    base_tokens = max(1, (total_in + total_out) - total_recovery_tokens)
    overhead_pct = (total_recovery_tokens / base_tokens) * 100.0 if total_recovery_tokens > 0 else 0.0
    lat = compute_latency_stats(turns)
    total_tok = total_in + total_out
    crc_row = compute_cache_reality_check(sheet)
    warm_usd = float(crc_row.get("warm_usd", 0.0))
    warm_out_share = float(crc_row.get("warm_output_share_pct", 0.0))
    tok_share = _out_share_of_tokens(total_out, total_tok)
    return {
        "label": label,
        "run_mode_badge": run_mode_badge(sheet),
        "track": track,
        "tag": tag,
        "payload_transform": pt_summary,
        "model": f"{sheet.provider}/{sheet.model}",
        "polyscore": str(score),
        "structural_torque": str(torque),
        "thermal_grade": grade,
        "thermal_multiplier": f"{thermal_mult:.2f}",
        "workload_hash": short_workload_verification_hash(w_hash)
        if w_hash not in ("", "n/a")
        else "n/a",
        "turns": str(len(turns)),
        "load": str(load_stage),
        "profile": str(load_stage),
        "invariant_mode": invariant_mode,
        "drift_turn": str(drift) if drift else "none",
        "first_unassisted_drop": str(first_drop) if first_drop else "none",
        "total_retries": str(total_retries),
        "recovery_tokens": f"+{total_recovery_tokens:,} ({overhead_pct:.1f}%)",
        "clean_recoveries": f"{clean_recoveries}/{turns_with_failures}",
        "cascading_regressions": str(total_cascading),
        "pass_rate": f"{intact}/{len(turns)}" if turns else "0/0",
        "input_tokens": f"{total_in:,}",
        "cached_input_tokens": f"{total_cached:,}",
        "cache_creation_input_tokens": f"{total_cache_creation:,}",
        "schema_churn_reprefill_tokens_total": str(
            sheet.metadata.get("schema_churn_reprefill_tokens_total", 0)
        ),
        "schema_churn_cost_penalty_usd": str(sheet.metadata.get("schema_churn_cost_penalty_usd", 0.0)),
        "output_tokens": f"{total_out:,}",
        "output_tokens_detail": _fmt_markdown_output_tokens_detail(
            total_out, total_tok, warm_out_share, warm_usd
        ),
        "output_token_share_pct": f"{tok_share:.1f}%",
        "warm_output_share_pct": f"{warm_out_share:.1f}%",
        "final_cost": f"${turns[-1].cumulative_cost_usd:.4f}" if turns else "$0.0000",
        "thermal_efficiency": f"{avg_eff:.4f}",
        "token_multiplier": f"{avg_mult:.1f}x",
        "thermal_bloat_turns": str(bloat_turns),
        "total_wall_time": _fmt_wall_time(lat["total_wall_ms"]),
        "median_latency": f"{lat['median_latency_ms']:,.1f} ms",
        "p95_latency": f"{lat['p95_latency_ms']:,.1f} ms",
    }


def _readme_badge_snippet(sheet: DynoRunSheet) -> str:
    drift = _first_drift_turn(sheet)
    intact = all(t.invariant_intact for t in sheet.turns) if sheet.turns else False
    if intact and drift is None:
        badge = "![Polycracker Dyno](https://img.shields.io/badge/dyno-invariants%20intact-brightgreen)"
        status = "passing"
    else:
        turn = drift if drift is not None else "?"
        badge = (
            f"![Polycracker Dyno]"
            f"(https://img.shields.io/badge/dyno-drift%20turn%20{turn}-red)"
        )
        status = "drift"
    return f"""### README badge snippet ({status})

```markdown
{badge}
```
"""


def _cta_footer_markdown() -> str:
    return dedent(
        """
        ---

        ## Polycracker

        > **Stop Context Detonation.** Eliminate multi-turn drift and cut token overhead with the
        > **Polycracker ECU** → [polycracker.dev](https://polycracker.dev)
        """
    ).strip()


def _telemetry_table_markdown(sheet: DynoRunSheet) -> str:
    header = (
        "| Turn | Input | Output | Cached In | Retries | Recov Tok | Cascading | Retention | Cost | Status |\n"
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |"
    )
    rows: list[str] = []
    for t in sheet.turns:
        if t.status == "API_ERROR":
            status = "API_ERROR"
        elif not t.invariant_intact:
            status = f"DRIFT ({t.repair_attempts}R)" if t.repair_attempts > 0 else "DRIFT"
        elif t.repair_attempts > 0:
            status = (
                f"REPAIRED ({t.repair_attempts}R/{t.cascading_regressions}C)"
                if t.cascading_regressions > 0
                else f"REPAIRED ({t.repair_attempts}R)"
            )
        elif t.thermal_bloat:
            status = "BLOAT"
        else:
            status = "INTACT"
        rows.append(
            f"| {t.turn} | {t.input_tokens:,} | {t.output_tokens:,} | {t.cached_input_tokens:,} "
            f"| {t.repair_attempts} | {t.recovery_tokens:,} | {t.cascading_regressions} "
            f"| {t.retention_score} | ${t.cumulative_cost_usd:.4f} | {status} |"
        )
    return header + "\n" + "\n".join(rows)


def _kpi_block_markdown(row: dict[str, str]) -> str:
    return dedent(
        f"""
        ### PolyScore — {row["label"]}

        - **PolyScore:** **{row["polyscore"]}** / 1000
        - **Breakdown:** Torque {row["structural_torque"]}/1000 · Thermal {row["thermal_grade"]} (×{row["thermal_multiplier"]}) · Load `{row["load"]}` · Mode `{row["invariant_mode"]}`
        - **Workload verification:** `{row["workload_hash"]}`

        ### KPI summary — {row["label"]}

        - **Run mode:** **`{row["run_mode_badge"]}`**
        - **Model:** `{row["model"]}`
        - **Eddy-Current load:** `{row["load"]}`
        - **Invariant mode:** `{row["invariant_mode"]}`
        - **Turns completed:** {row["turns"]}
        - **Invariant pass rate:** {row["pass_rate"]}
        - **First unassisted drop:** {row["first_unassisted_drop"]}
        - **Terminal drift turn:** {row["drift_turn"]}
        - **Total repair retries:** {row["total_retries"]}
        - **Recovery token overhead:** {row["recovery_tokens"]}
        - **Clean recoveries:** {row["clean_recoveries"]}
        - **Cascading regressions:** {row["cascading_regressions"]}
        - **Total input tokens:** {row["input_tokens"]}
        - **Cached input tokens:** {row["cached_input_tokens"]}
        - **Total output tokens:** {row["output_tokens"]}
        - **Total wall time:** {row["total_wall_time"]}
        - **Median turn latency:** {row["median_latency"]}
        - **P95 turn latency:** {row["p95_latency"]}
        - **Final cost (USD):** {row["final_cost"]}
        - **Avg thermal efficiency:** {row["thermal_efficiency"]}
        - **Avg token multiplier:** {row["token_multiplier"]}
        - **Thermal bloat turns:** {row["thermal_bloat_turns"]}
        """
    ).strip()


def _autopsy_markdown(sheet: DynoRunSheet) -> str:
    if sheet.autopsy is None:
        return "_No Black Box Autopsy recorded (run completed without invariant drift)._"
    autopsy = sheet.autopsy
    noise = autopsy.adversarial_context_noise or "(no context noise captured)"
    diff = autopsy.unified_diff or "(empty diff)"
    return dedent(
        f"""
        ## Black Box Autopsy (turn {autopsy.previous_turn:02d} → {autopsy.drift_turn:02d})

        ### Adversarial context at drift

        ```
        {noise.strip()}
        ```

        ### Unified {autopsy.artifact_label} diff

        ```diff
        {diff.strip()}
        ```
        """
    ).strip()


def export_markdown_report(
    sheet: DynoRunSheet,
    results_dir: str | Path = "results",
    *,
    compare_sheet: DynoRunSheet | None = None,
    cache_ttl_turns: int | None = None,
) -> Path:
    """Export GitHub-flavored Markdown dyno report for one run (optional head-to-head compare)."""
    out_root = Path(results_dir)
    if out_root.suffix.lower() == ".md":
        out_path = out_root
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        tag = sheet.metadata.get("tag")
        tag_prefix = f"{_sanitize_tag_slug(str(tag))}_" if tag else ""
        out_path = _unique_result_path(out_root, f"dyno_report_{tag_prefix}{stamp}", ".md")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    row = _sheet_summary_row("Run", sheet)
    sparkline = _ascii_token_curve([t.input_tokens for t in sheet.turns])
    mode_badge = run_mode_badge(sheet)
    title = (
        "# Polycracker Dyno — Head-to-Head Report"
        if compare_sheet is not None
        else f"# Polycracker Dyno — Run Report [{mode_badge}]"
    )

    sections = [
        title,
        "",
        f"**Execution Mode:** **`{mode_badge}`**  ",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`  ",
        f"Run window: `{sheet.started_at}` → `{sheet.finished_at or 'n/a'}`",
        "",
        f"> {workload_verification_badge(sheet)}",
        "",
        _readme_badge_snippet(sheet),
        "",
        _kpi_block_markdown(row),
        "",
        "### Input token growth (ASCII)",
        "",
        "```text",
        sparkline,
        "```",
        "",
        "## Turn telemetry",
        "",
        _telemetry_table_markdown(sheet),
    ]
    has_breakdown = any(
        (getattr(t, "schema_tokens", 0) or getattr(t, "tool_return_tokens", 0) or getattr(t, "history_tokens", 0))
        for t in sheet.turns
    )
    if has_breakdown:
        tot_schema = sum(getattr(t, "schema_tokens", 0) for t in sheet.turns)
        tot_tool = sum(getattr(t, "tool_return_tokens", 0) for t in sheet.turns)
        tot_hist = sum(getattr(t, "history_tokens", 0) for t in sheet.turns)
        tot_out = sum(t.output_tokens for t in sheet.turns)
        sections.extend(
            [
                "",
                "### Token Source Breakdown (Cumulative)",
                "",
                f"- **Schema / Tools:** {tot_schema:,} · **Tool Returns:** {tot_tool:,} · **Conversation History:** {tot_hist:,} · **Output Tokens:** {tot_out:,}",
                "- _Note: Component shares are client-side estimates reconciled to provider-reported `input_tokens` (and scaled proportionally when an external proxy compresses payloads in transit)._",
            ]
        )

    crc_primary = compute_cache_reality_check(sheet, human_ttl_turns=cache_ttl_turns)
    sections.extend(["", _cache_reality_markdown(crc_primary)])
    sections.extend(["", _autopsy_markdown(sheet)])

    if compare_sheet is not None:
        label_a = str(sheet.metadata.get("tag") or "Run A")
        label_b = str(compare_sheet.metadata.get("tag") or "Run B")
        row_a = _sheet_summary_row(label_a, sheet)
        row_b = _sheet_summary_row(label_b, compare_sheet)
        curve_a = _ascii_token_curve([t.input_tokens for t in sheet.turns])
        curve_b = _ascii_token_curve([t.input_tokens for t in compare_sheet.turns])
        version_note = scoring_version_compare_banner(sheet, compare_sheet)
        mode_note = run_mode_compare_banner(sheet, compare_sheet)
        head_sections: list[str] = [
                "",
                "## Head-to-head comparison",
                "",
        ]
        if mode_note:
            head_sections.extend(["", f"> **{mode_note}**", ""])
        if version_note:
            head_sections.extend(["", f"> **{version_note}**", ""])
        head_sections.extend(
            [
                f"| Metric | {label_a} | {label_b} |",
                "| --- | --- | --- |",
                f"| Run mode | **`{row_a['run_mode_badge']}`** | **`{row_b['run_mode_badge']}`** |",
                f"| Track | `{row_a['track']}` | `{row_b['track']}` |",
                f"| Model | `{row_a['model']}` | `{row_b['model']}` |",
                f"| Payload transform | `{row_a['payload_transform']}` | `{row_b['payload_transform']}` |",
                f"| Load | `{row_a['load']}` | `{row_b['load']}` |",
                f"| Invariant mode | `{row_a['invariant_mode']}` | `{row_b['invariant_mode']}` |",
                f"| Workload hash | `{row_a['workload_hash']}` | `{row_b['workload_hash']}` |",
                f"| PolyScore | **{row_a['polyscore']}** | **{row_b['polyscore']}** |",
                f"| Structural Torque | {row_a['structural_torque']} | {row_b['structural_torque']} |",
                f"| Thermal Grade | {row_a['thermal_grade']} (x{row_a['thermal_multiplier']}) | {row_b['thermal_grade']} (x{row_b['thermal_multiplier']}) |",
                f"| Turns | {row_a['turns']} | {row_b['turns']} |",
                f"| First unassisted drop | {row_a['first_unassisted_drop']} | {row_b['first_unassisted_drop']} |",
                f"| Terminal drift turn | {row_a['drift_turn']} | {row_b['drift_turn']} |",
                f"| Repair retries | {row_a['total_retries']} | {row_b['total_retries']} |",
                f"| Cascading regressions | {row_a['cascading_regressions']} | {row_b['cascading_regressions']} |",
                f"| Recovery overhead | {row_a['recovery_tokens']} | {row_b['recovery_tokens']} |",
                f"| Input tokens | {row_a['input_tokens']} | {row_b['input_tokens']} |",
                f"| Output tokens | {row_a['output_tokens_detail']} | {row_b['output_tokens_detail']} |",
                f"| Output token share (of in+out) | {row_a['output_token_share_pct']} | {row_b['output_token_share_pct']} |",
                f"| Warm-cache output cost share | {row_a['warm_output_share_pct']} | {row_b['warm_output_share_pct']} |",
                f"| Total wall time | {row_a['total_wall_time']} | {row_b['total_wall_time']} |",
                f"| Median turn latency | {row_a['median_latency']} | {row_b['median_latency']} |",
                f"| P95 turn latency | {row_a['p95_latency']} | {row_b['p95_latency']} |",
                f"| BSFC (in/out) | {row_a['token_multiplier']} | {row_b['token_multiplier']} |",
                f"| Final cost | {row_a['final_cost']} | {row_b['final_cost']} |",
                "",
                "```text",
                f"A ({label_a}): {curve_a}",
                f"B ({label_b}): {curve_b}",
                "```",
            ]
        )
        crc_b = compute_cache_reality_check(compare_sheet, human_ttl_turns=cache_ttl_turns)
        try:
            out_a_n = int(str(row_a["output_tokens"]).replace(",", ""))
            out_b_n = int(str(row_b["output_tokens"]).replace(",", ""))
        except ValueError:
            out_a_n = out_b_n = 0
        out_delta_n = out_b_n - out_a_n
        out_pct_note = ""
        if out_a_n > 0:
            out_pct_note = f" ({(out_delta_n / out_a_n) * 100.0:+.1f}%)"
        elif out_b_n > 0:
            out_pct_note = " (+100.0%)"
        head_sections.extend(
            [
                "",
                f"> **Stock vs Tuned output token delta (B vs A):** {out_delta_n:+,} tokens{out_pct_note}",
            ]
        )
        head_sections.extend(
            [
                "",
                _cache_reality_markdown(crc_b, heading=f"### Cache Reality Check — {label_b}"),
            ]
        )
        sections.extend(head_sections)

    sections.extend(["", _cta_footer_markdown(), ""])
    out_path.write_text("\n".join(sections), encoding="utf-8")
    return out_path


def export_markdown_report_from_paths(
    sheet_a_path: str | Path,
    sheet_b_path: str | Path,
    results_dir: str | Path = "results",
    *,
    cache_ttl_turns: int | None = None,
) -> Path:
    """Compare two dyno sheet JSON files in a Markdown report."""
    return export_markdown_report(
        load_dyno_sheet(sheet_a_path),
        results_dir,
        compare_sheet=load_dyno_sheet(sheet_b_path),
        cache_ttl_turns=cache_ttl_turns,
    )


def render_summary(sheet: DynoRunSheet, console: Console | None = None) -> None:
    console = console or Console()
    turns = sheet.turns
    if not turns:
        console.print("[yellow]No turn data to summarize.[/yellow]")
        return

    total_input = sum(t.input_tokens for t in turns)
    total_cached = sum(t.cached_input_tokens for t in turns)
    total_output = sum(t.output_tokens for t in turns)
    total_latency = sum(t.latency_ms for t in turns)
    final_cost = turns[-1].cumulative_cost_usd
    intact_count = sum(1 for t in turns if t.invariant_intact)
    drift_turns = [t.turn for t in turns if not t.invariant_intact]
    first_drift = drift_turns[0] if drift_turns else None

    summary = Table(title="Dyno Benchmark Summary", box=box.ROUNDED, expand=False)
    summary.add_column("Metric", style="bold", no_wrap=True)
    summary.add_column("Value", justify="right", no_wrap=True)
    load_stage = sheet.metadata.get("load", sheet.metadata.get("profile", "n/a"))
    avg_eff = sum(t.thermal_efficiency_ratio for t in turns) / len(turns)
    _refresh_turn_bsfc_flags(sheet)
    agg = _compute_bsfc_aggregate(sheet)
    avg_bsfc = float(agg["avg_bsfc"])
    peak_bsfc = float(agg["peak_bsfc"])
    yield_ratio = float(agg["yield_ratio"])
    bloat_turns = int(agg["bloat_turns"])
    torque = sheet.structural_torque if sheet.structural_torque is not None else compute_structural_torque(sheet)
    eff_grade, eff_mult = compute_effective_thermal(sheet)
    grade = sheet.thermal_grade or eff_grade
    thermal_mult = float(sheet.metadata.get("effective_thermal_multiplier", eff_mult))
    score = (
        sheet.polyscore
        if sheet.polyscore is not None
        else calculate_polyscore(torque, grade, thermal_multiplier_override=thermal_mult)
    )
    verify_badge = workload_verification_badge(sheet)
    integrity_badge = run_integrity_badge(sheet)
    ps_label = polyscore_version_label(sheet)

    hero = Text()
    hero.append(f"🏎️ {ps_label.upper()}: ", style="bold")
    hero.append(f"{score}", style="bold bright_green")
    hero.append(" / 1000", style="bold")
    hero.append("\n")
    hero.append(
        f"(Torque: {torque}/1000 | Thermal: {grade} [x{thermal_mult:.2f}] | Load: {load_stage})",
        style="dim",
    )
    hero.append("\n")
    hero.append(verify_badge, style="cyan")
    hero.append("\n")
    hero.append(integrity_badge, style="bold yellow" if "TAMPERED" in integrity_badge else "green")
    polyscore_hero = Panel(hero, border_style="bright_green", padding=(1, 2))

    track = str(sheet.metadata.get("track", "sql"))
    summary.add_row("Track", track)
    if track == "mcp":
        summary.add_row("Tool protocol", str(sheet.metadata.get("tool_protocol", "native")))
    pt_stats = sheet.metadata.get("payload_transform")
    if isinstance(pt_stats, dict):
        summary.add_row(
            "Payload transform",
            f"{pt_stats.get('reduction_pct', 0.0):.1f}% saved ({pt_stats.get('transformed_chars', 0):,}/{pt_stats.get('raw_chars', 0):,} chars)",
        )
    summary.add_row("Eddy-Current load", str(load_stage))
    lat = compute_latency_stats(turns)
    summary.add_row("Run mode", run_mode_badge(sheet))
    summary.add_row("Provider / Model", f"{sheet.provider} / {sheet.model}")
    summary.add_row("Turns completed", str(len(turns)))
    summary.add_row("Effective yield (out/in)", f"{yield_ratio:.1%}")
    summary.add_row("BSFC token bloat (in/out)", f"{avg_bsfc:.1f}x avg (peak {peak_bsfc:.1f}x)")
    summary.add_row("Avg thermal efficiency", f"{avg_eff:.4f}")
    summary.add_row("Thermal bloat turns", str(bloat_turns))
    runaway = sheet.metadata.get("context_runaway_factor")
    if runaway is not None:
        summary.add_row("Context runaway vs pre-drop", f"{runaway:.1f}x total input")
    post_fail = sheet.metadata.get("post_failure_runaway_tokens")
    if post_fail:
        summary.add_row("Post-failure token burn", f"{int(post_fail):,} tokens")
    summary.add_row("Invariant intact rate", f"{intact_count}/{len(turns)}")
    summary.add_row("First drift turn", str(first_drift) if first_drift else "none")
    summary.add_row("Total input tokens", f"{total_input:,}")
    summary.add_row("Cached input tokens", f"{total_cached:,}")
    summary.add_row("Total output tokens", f"{total_output:,}")
    summary.add_row("Total wall time", _fmt_wall_time(lat["total_wall_ms"]))
    summary.add_row("Median turn latency", f"{lat['median_latency_ms']:,.1f} ms")
    summary.add_row("P95 turn latency", f"{lat['p95_latency_ms']:,.1f} ms")
    summary.add_row("Final cumulative cost (USD)", f"${final_cost:.4f}")

    invariant_mode = str(sheet.metadata.get("invariant_mode", "baseline"))
    max_retries_cfg = int(sheet.metadata.get("max_retries", 0) or 0)
    (
        total_retries,
        total_cascading,
        total_recovery_tokens,
        clean_recoveries,
        turns_with_failures,
        first_unassisted_drop,
    ) = _recovery_totals(sheet)
    recovery_anchor = min(_pre_failure_token_base(sheet), PRE_FAILURE_TOKEN_CAP)
    overhead_pct = (
        (total_recovery_tokens / recovery_anchor) * 100.0
        if total_recovery_tokens > 0 and recovery_anchor > 0
        else 0.0
    )
    thermal_penalty_pct = overhead_pct * RECOVERY_PENALTY_COEFFICIENT
    base_thermal = str(sheet.metadata.get("base_thermal_grade", grade))
    retry_and_regression_tax = (total_retries * 15) + (total_cascading * 45)

    containment = Table(
        title="POST-FAILURE CONTAINMENT & RECOVERY",
        box=box.ROUNDED,
        expand=False,
    )
    containment.add_column("Metric", style="bold", no_wrap=True)
    containment.add_column("Value", justify="right", no_wrap=True)
    if invariant_mode == "baseline" and max_retries_cfg == 0 and total_retries == 0:
        containment.add_row("Invariant Mode", "baseline")
        containment.add_row("Self-Repair Status", "N/A (Unassisted Baseline)")
        containment.add_row(
            "First Unassisted Drop",
            f"Turn {first_unassisted_drop}" if first_unassisted_drop else "none",
        )
        containment.add_row(
            "Terminal Drift Turn",
            f"Turn {first_drift}" if first_drift else "none",
        )
    else:
        containment.add_row("Invariant Mode", invariant_mode)
        containment.add_row(
            "First Unassisted Drop",
            f"Turn {first_unassisted_drop}" if first_unassisted_drop else "none",
        )
        containment.add_row(
            "Terminal Drift Turn",
            f"Turn {first_drift}" if first_drift else "none",
        )
        containment.add_row("Total Repair Retries", str(total_retries))
        containment.add_row(
            "Recovery Token Overhead",
            f"+{total_recovery_tokens:,} tokens (+{overhead_pct:.1f}% vs pre-drop · -{thermal_penalty_pct:.1f}% thermal mult)",
        )
        containment.add_row(
            "Thermal grade (base → effective)",
            f"{base_thermal} → {grade} [x{thermal_mult:.2f}]",
        )
        containment.add_row(
            "Clean Recoveries",
            f"{clean_recoveries} / {turns_with_failures}",
        )
        containment.add_row(
            "Cascading Regressions",
            f"{total_cascading} (Secondary invariants broken)",
        )
        containment.add_row(
            "Retry & Regression Tax",
            f"-{retry_and_regression_tax} pts ({total_retries} retries, {total_cascading} cascading breaks)",
        )

    drift_line = Text()
    if first_drift:
        drift_line.append("Critical drift detected", style="bold red")
        drift_line.append(f" starting at turn {first_drift}.")
    else:
        drift_line.append("All turns preserved fk_user_id.", style="bold green")

    input_curve = [t.input_tokens for t in turns]
    sparkline = _ascii_token_curve(input_curve)
    spark_panel = Panel(
        Text.from_markup(
            f"[bold]Input token trend[/bold]  [cyan]{sparkline}[/cyan]\n"
            f"[dim]min {min(input_curve):,} → max {max(input_curve):,} tokens "
            f"({len(turns)} turns)[/dim]"
        ),
        title="Context inflation sparkline",
        border_style="cyan",
        padding=(0, 1),
    )

    out_eff = _output_efficiency_totals(sheet)
    output_efficiency_table = Table(
        title="OUTPUT EFFICIENCY (ISOLATED)",
        box=box.ROUNDED,
        expand=False,
    )
    output_efficiency_table.add_column("Metric", style="bold", no_wrap=True)
    output_efficiency_table.add_column("Value", justify="right", no_wrap=True)
    output_efficiency_table.add_row(
        "Net Diff (Cumulative)",
        f"+{out_eff['total_lines_added']:,} / -{out_eff['total_lines_removed']:,} lines "
        f"({out_eff['total_net_diff_lines']:,} lines touched)",
    )
    output_efficiency_table.add_row(
        "Avg Net Diff / Turn",
        f"+{out_eff['avg_lines_added']:.1f} / -{out_eff['avg_lines_removed']:.1f} lines "
        f"({out_eff['avg_net_diff_lines']:.1f} avg)",
    )
    output_efficiency_table.add_row(
        "Collateral Churn (Excess Edit Dist)",
        f"{out_eff['total_collateral_churn_chars']:,} chars rewritten "
        f"({out_eff['avg_collateral_churn_chars']:,.1f}/turn)",
    )
    peak_turn_label = (
        f"Turn {out_eff['peak_churn_turn']} ({out_eff['peak_churn_chars']:,} chars)"
        if out_eff["peak_churn_turn"] is not None
        else "none"
    )
    output_efficiency_table.add_row("Peak Turn Churn", peak_turn_label)

    parts: list[RenderableType] = [
        polyscore_hero,
        output_efficiency_table,
        summary,
        containment,
        spark_panel,
        drift_line,
    ]
    first_drift_row = next((t for t in turns if not t.invariant_intact), None)
    if first_drift_row is not None:
        parts.append(
            Panel(
                Text(first_drift_row.notes, style="bold red"),
                title=f"[bold red]Invariant dropped — turn {first_drift_row.turn:02d}[/bold red]",
                border_style="red",
                padding=(1, 2),
            )
        )

    console.print()
    console.print(Panel(Group(*parts), border_style="green"))


def _cumulative_torque_series(sheet: DynoRunSheet) -> list[int]:
    """Compute progressive Structural Torque at each turn 1..N for the Power Band chart."""
    turns = sheet.turns
    if not turns:
        return []
    series: list[int] = []
    for idx in range(1, len(turns) + 1):
        partial = DynoRunSheet(
            started_at=sheet.started_at,
            finished_at=sheet.finished_at,
            provider=sheet.provider,
            model=sheet.model,
            total_turns=sheet.total_turns,
            turns=turns[:idx],
            metadata=dict(sheet.metadata),
        )
        series.append(compute_structural_torque(partial))
    return series


def export_html_dyno_chart(
    sheet: DynoRunSheet,
    results_dir: str | Path = "results",
    *,
    cache_ttl_turns: int | None = None,
) -> Path:
    """Self-contained dark-mode HTML dashboard with Chart.js dyno plots."""
    turns = sheet.turns
    labels = [str(t.turn) for t in turns]
    input_tokens = [t.input_tokens for t in turns]
    output_tokens_series = [t.output_tokens for t in turns]
    schema_tokens_series = [getattr(t, "schema_tokens", 0) for t in turns]
    tool_return_tokens_series = [getattr(t, "tool_return_tokens", 0) for t in turns]
    history_tokens_series = [getattr(t, "history_tokens", 0) for t in turns]
    has_source_breakdown = any(
        (s > 0 or tr > 0 or h > 0)
        for s, tr, h in zip(schema_tokens_series, tool_return_tokens_series, history_tokens_series)
    )
    recovery_tokens_series = [t.recovery_tokens for t in turns]
    repair_attempts_series = [t.repair_attempts for t in turns]
    cascading_series = [t.cascading_regressions for t in turns]
    costs = [t.cumulative_cost_usd for t in turns]
    collateral_churn_series = [t.collateral_churn_chars for t in turns]
    net_diff_series = [t.net_diff_lines for t in turns]
    lines_added_series = [t.lines_added for t in turns]
    lines_removed_series = [t.lines_removed for t in turns]
    torque_series = _cumulative_torque_series(sheet)
    retention_pct = []
    for t in turns:
        frac = parse_retention_fraction(t.retention_score)
        retention_pct.append(round(frac * 100, 2) if frac is not None else None)

    out_eff = _output_efficiency_totals(sheet)
    peak_churn_label = (
        f"Turn {out_eff['peak_churn_turn']} ({out_eff['peak_churn_chars']:,} chars)"
        if out_eff["peak_churn_turn"] is not None
        else "none"
    )

    drift_turn = _first_drift_turn(sheet)
    lat_stats = compute_latency_stats(turns)
    mode_badge = run_mode_badge(sheet)
    mode_badge_cls = "mode-badge sim" if mode_badge == "SIMULATED" else "mode-badge live"
    crc = compute_cache_reality_check(sheet, human_ttl_turns=cache_ttl_turns)
    crc_panel_html = _cache_reality_html(crc)
    total_input = sum(t.input_tokens for t in turns)
    total_output = sum(t.output_tokens for t in turns)
    intact = sum(1 for t in turns if t.invariant_intact)
    final_cost = turns[-1].cumulative_cost_usd if turns else 0.0
    pass_rate = f"{intact}/{len(turns)}" if turns else "0/0"
    load_stage = sheet.metadata.get("load", sheet.metadata.get("profile", "n/a"))
    invariant_mode = str(sheet.metadata.get("invariant_mode", "baseline"))
    (
        total_retries,
        total_cascading,
        total_recovery_tokens,
        clean_recoveries,
        turns_with_failures,
        first_unassisted_drop,
    ) = _recovery_totals(sheet)
    _refresh_turn_bsfc_flags(sheet)
    agg = _compute_bsfc_aggregate(sheet)
    recovery_anchor = min(_pre_failure_token_base(sheet), PRE_FAILURE_TOKEN_CAP)
    overhead_pct = (
        (total_recovery_tokens / recovery_anchor) * 100.0
        if total_recovery_tokens > 0 and recovery_anchor > 0
        else 0.0
    )
    thermal_penalty_pct = overhead_pct * RECOVERY_PENALTY_COEFFICIENT
    retry_and_regression_tax = (total_retries * 15) + (total_cascading * 45)
    avg_eff = sum(t.thermal_efficiency_ratio for t in turns) / len(turns) if turns else 0.0
    avg_bsfc = float(agg["avg_bsfc"])
    peak_bsfc = float(agg["peak_bsfc"])
    yield_ratio = float(agg["yield_ratio"])
    bloat_turns = int(agg["bloat_turns"])
    runaway = sheet.metadata.get("context_runaway_factor")
    post_fail_tokens = int(sheet.metadata.get("post_failure_runaway_tokens") or 0)
    torque = sheet.structural_torque if sheet.structural_torque is not None else compute_structural_torque(sheet)
    eff_grade, eff_mult = compute_effective_thermal(sheet)
    grade = sheet.thermal_grade or eff_grade
    base_thermal = str(sheet.metadata.get("base_thermal_grade", grade))
    thermal_mult = float(sheet.metadata.get("effective_thermal_multiplier", eff_mult))
    score = (
        sheet.polyscore
        if sheet.polyscore is not None
        else calculate_polyscore(torque, grade, thermal_multiplier_override=thermal_mult)
    )
    verify_badge = workload_verification_badge(sheet)
    integrity_badge = run_integrity_badge(sheet)
    ps_version = polyscore_version_label(sheet)
    track = str(sheet.metadata.get("track", "sql"))
    pt_stats = sheet.metadata.get("payload_transform")
    pt_kpi = (
        f'<div class="kpi"><label>Payload Transform</label><strong>{pt_stats.get("reduction_pct", 0.0):.1f}% saved ({pt_stats.get("transformed_chars", 0):,}/{pt_stats.get("raw_chars", 0):,} chars)</strong></div>'
        if isinstance(pt_stats, dict)
        else ""
    )
    hero_subtext = f"Track {track.upper()} · Torque {torque} · Thermal {grade} ({thermal_mult:.2f}x) · Load {load_stage} · Mode {invariant_mode}"

    drift_turn_js = "null" if drift_turn is None else str(drift_turn)

    diff_html = autopsy_diff_to_html(sheet.autopsy)
    noise_html = ""
    if sheet.autopsy and sheet.autopsy.adversarial_context_noise:
        noise_html = escape(sheet.autopsy.adversarial_context_noise)

    esc_provider = escape(str(sheet.provider))
    esc_model = escape(str(sheet.model))
    esc_verify_badge = escape(verify_badge)
    esc_integrity_badge = escape(integrity_badge)
    esc_ps_version = escape(ps_version)
    esc_hero_subtext = escape(hero_subtext)
    esc_load_stage = escape(str(load_stage))
    esc_invariant_mode = escape(invariant_mode)
    js_labels = _js_json(labels)
    js_input_tokens = _js_json(input_tokens)
    js_recovery_tokens = _js_json(recovery_tokens_series)
    js_repair_attempts = _js_json(repair_attempts_series)
    js_cascading = _js_json(cascading_series)
    js_costs = _js_json(costs)
    js_retention_pct = _js_json(retention_pct)
    js_torque_series = _js_json(torque_series)
    js_collateral_churn = _js_json(collateral_churn_series)
    js_net_diff = _js_json(net_diff_series)
    js_lines_added = _js_json(lines_added_series)
    js_lines_removed = _js_json(lines_removed_series)

    out_root = Path(results_dir)
    if out_root.suffix.lower() == ".html":
        out_path = out_root
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        tag = sheet.metadata.get("tag")
        tag_prefix = f"{_sanitize_tag_slug(str(tag))}_" if tag else ""
        out_path = _unique_result_path(out_root, f"dyno_chart_{tag_prefix}{stamp}", ".html")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Polycracker Dyno — {esc_provider}/{esc_model}</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #0d1117;
      --panel: #161b22;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #58a6ff;
      --good: #3fb950;
      --bad: #ff4d4f;
      --border: #30363d;
    }}
    * {{ box-sizing: border-box; }}
    {_CHART_OVERFLOW_SAFE_CSS}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1100px; margin: 0 auto; padding: 24px 16px 48px; }}
    h1 {{ font-size: 1.35rem; margin: 0 0 8px; }}
    .sub {{ color: var(--muted); margin-bottom: 20px; font-size: 0.9rem; }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
    }}
    .kpi label {{ display: block; font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi strong {{ font-size: 1.15rem; }}
    .kpi.hero {{
      grid-column: 1 / -1;
      border-color: #388bfd;
      background: linear-gradient(135deg, #1c2333 0%, #161b22 100%);
    }}
    .kpi.hero .polyscore-value {{
      display: block;
      font-size: 2.75rem;
      font-weight: 700;
      line-height: 1.1;
      margin: 4px 0 8px;
      color: var(--good);
    }}
    .kpi.hero .poly-sub {{ font-size: 0.95rem; color: var(--muted); margin-top: 4px; }}
    .verify {{
      display: inline-block;
      margin-top: 8px;
      font-size: 0.82rem;
      color: var(--good);
      font-family: ui-monospace, monospace;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 20px;
    }}
    canvas {{ max-height: 420px; }}
    .autopsy-noise {{
      white-space: pre-wrap;
      font-size: 0.85rem;
      color: var(--muted);
      border-left: 3px solid #d29922;
      padding-left: 12px;
      margin-bottom: 16px;
    }}
    .diff-wrap {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.78rem;
      overflow-x: auto;
      border-radius: 8px;
      border: 1px solid var(--border);
      padding: 8px;
      background: #010409;
    }}
    .diff-add {{ color: #3fb950; }}
    .diff-del {{ color: #ff7b72; }}
    .diff-hunk {{ color: var(--accent); }}
    .diff-meta {{ color: var(--muted); }}
    .diff-ctx {{ color: var(--text); }}
    .cta {{
      margin-top: 28px;
      padding: 16px 18px;
      border-radius: 10px;
      border: 1px solid #238636;
      background: linear-gradient(90deg, #122117, #161b22);
      font-size: 0.95rem;
    }}
    .cta a {{ color: #58a6ff; }}
    .mode-badge {{
      display: inline-block;
      vertical-align: middle;
      margin-left: 10px;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
    }}
    .mode-badge.sim {{
      background: rgba(240, 136, 62, 0.18);
      border: 1px solid rgba(240, 136, 62, 0.55);
      color: #f0883e;
    }}
    .mode-badge.live {{
      background: rgba(63, 185, 80, 0.18);
      border: 1px solid rgba(63, 185, 80, 0.55);
      color: #3fb950;
    }}
    .chart-footnote {{
      margin: 10px 0 0;
      font-size: 0.76rem;
      color: var(--muted);
      font-style: italic;
    }}
    .crc-meta {{ margin: 0 0 10px; font-size: 0.82rem; color: var(--muted); }}
    .crc-note {{ margin: 8px 0 0; font-size: 0.78rem; color: var(--muted); }}
    .crc-subpanel {{ min-width: 0; }}
    .crc-heading {{ margin: 0 0 4px; font-size: 1rem; }}
    .crc-subtitle {{ margin: 0 0 10px; font-size: 0.78rem; color: var(--muted); line-height: 1.45; }}
    .crc-table-scroll {{ overflow-x: auto; max-width: 100%; -webkit-overflow-scrolling: touch; }}
    .crc-table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    .crc-table th, .crc-table td {{ padding: 7px 10px; border-bottom: 1px solid #21262d; text-align: left; }}
    .crc-table th {{ color: var(--muted); font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .crc-table .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .crc-table .crc-warn td {{ background: rgba(240, 136, 62, 0.08); }}
    .crc-table-compact th, .crc-table-compact td {{ padding: 4px 6px; font-size: 0.76rem; }}
    .crc-table-compact th {{ white-space: nowrap; }}
    .crc-recorded td {{ background: rgba(88, 166, 255, 0.06); }}
    .crc-muted {{ color: var(--muted); }}
    .crc-good {{ color: var(--good); }}
    .crc-accent {{ color: var(--accent); }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>🏎️ Polycracker Dyno Chart <span class="{mode_badge_cls}">{escape(mode_badge)}</span></h1>
    <p class="sub">Run {sheet.started_at} → {sheet.finished_at or "in progress"} · profile {sheet.metadata.get("profile", "n/a")}</p>
    <div class="kpis">
      <div class="kpi hero">
        <label>{esc_ps_version}</label>
        <span class="polyscore-value">{score}</span>
        <div class="poly-sub">{esc_hero_subtext}</div>
        <span class="verify">{esc_verify_badge}</span>
        <span class="verify">{esc_integrity_badge}</span>
      </div>
      <div class="kpi"><label>Load Stage</label><strong>{esc_load_stage}</strong></div>
      <div class="kpi"><label>Invariant Mode</label><strong>{esc_invariant_mode}</strong></div>
      <div class="kpi"><label>Model</label><strong>{esc_provider}/{esc_model}</strong></div>
      {pt_kpi}
      <div class="kpi"><label>First Unassisted Drop</label><strong>{f"Turn {first_unassisted_drop}" if first_unassisted_drop else "none"}</strong></div>
      <div class="kpi"><label>Terminal Drift Turn</label><strong>{f"Turn {drift_turn}" if drift_turn else "none"}</strong></div>
      <div class="kpi"><label>Total Repair Retries</label><strong>{total_retries} ({clean_recoveries}/{turns_with_failures} clean)</strong></div>
      <div class="kpi"><label>Cascading Regressions</label><strong>{total_cascading}</strong></div>
      <div class="kpi"><label>Retry &amp; Regression Tax</label><strong>-{retry_and_regression_tax} pts ({total_retries} retries, {total_cascading} cascading breaks)</strong></div>
      <div class="kpi"><label>BSFC Token Bloat (in/out)</label><strong>{avg_bsfc:.1f}x avg · peak {peak_bsfc:.1f}x · yield {yield_ratio:.1%}</strong></div>
      <div class="kpi"><label>Context Runaway</label><strong>{f"{runaway:.1f}x vs pre-drop" if runaway is not None else "n/a"} · {post_fail_tokens:,} post-failure tok</strong></div>
      <div class="kpi"><label>Recovery Token Overhead</label><strong>+{total_recovery_tokens:,} tok (+{overhead_pct:.1f}% vs pre-drop → {base_thermal}→{grade} x{thermal_mult:.2f})</strong></div>
      <div class="kpi"><label>Thermal Bloat Turns</label><strong>{bloat_turns}</strong></div>
      <div class="kpi"><label>Thermal Efficiency</label><strong>{avg_eff:.4f}</strong></div>
      <div class="kpi"><label>Net Diff (Cumulative)</label><strong>+{out_eff['total_lines_added']:,} / -{out_eff['total_lines_removed']:,} ({out_eff['total_net_diff_lines']:,} lines · {out_eff['avg_net_diff_lines']:.1f}/turn)</strong></div>
      <div class="kpi"><label>Collateral Churn (Excess Edit Dist)</label><strong>{out_eff['total_collateral_churn_chars']:,} chars ({out_eff['avg_collateral_churn_chars']:,.1f}/turn · Peak {peak_churn_label})</strong></div>
      <div class="kpi"><label>Total Tokens (in+out)</label><strong>{total_input + total_output:,}</strong></div>
      <div class="kpi"><label>Total Wall Time</label><strong>{_fmt_wall_time(lat_stats['total_wall_ms'])}</strong></div>
      <div class="kpi"><label>Median Turn Latency</label><strong>{lat_stats['median_latency_ms']:,.1f} ms</strong></div>
      <div class="kpi"><label>P95 Turn Latency</label><strong>{lat_stats['p95_latency_ms']:,.1f} ms</strong></div>
      <div class="kpi"><label>Total Cost</label><strong>${final_cost:.4f}</strong></div>
      <div class="kpi"><label>Invariant Pass Rate</label><strong>{pass_rate}</strong></div>
    </div>
    <div class="panel">
      <h2 style="margin-top:0;margin-bottom:4px;font-size:1rem;">⚡ Power Band vs. Parasitic Output Churn (Dyno Crossover)</h2>
      <p style="margin:0 0 12px;font-size:0.82rem;color:var(--muted);">Left Y: Structural Torque (0–1000) &amp; Retention (%) · Right Y: Collateral Churn (excess edit chars) &amp; Net Diff (lines touched)</p>
      <canvas id="dynoPowerPlot"></canvas>
    </div>
    <div class="panel">
      <h2 style="margin-top:0;margin-bottom:4px;font-size:1rem;">🔥 Fuel Burn &amp; Context Telemetry (Tokens &amp; Cost)</h2>
      <p style="margin:0 0 12px;font-size:0.82rem;color:var(--muted);">Left Y: Input Tokens &amp; Self-Repair Recovery Tokens · Right Y: Cumulative API Cost (USD)</p>
      <canvas id="dynoTokenPlot"></canvas>
    </div>
    <div class="panel">
      <h2 style="margin-top:0;margin-bottom:4px;font-size:1rem;">🧩 Token Source Breakdown (Per Turn)</h2>
      <p style="margin:0 0 12px;font-size:0.82rem;color:var(--muted);">Stacked token composition per turn: Schema / Tools, Tool Returns, Conversation History, and Output Tokens</p>
      {"<canvas id=\"dynoSourcePlot\"></canvas>" if has_source_breakdown else "<p style=\"margin:0;font-size:0.84rem;color:var(--muted);\">Token source breakdown not recorded on this legacy run sheet (pre-0.7.0).</p>"}
      <p class="chart-footnote">Note: Component shares are client-side estimates reconciled to provider-reported input_tokens (and scaled proportionally when an external proxy compresses payloads in transit).</p>
    </div>
    {crc_panel_html}
    <div class="panel">
      <h2 style="margin-top:0;font-size:1rem;">Black Box Autopsy</h2>
      <div class="autopsy-noise">{noise_html or "No adversarial context captured."}</div>
      <div class="diff-wrap">{diff_html}</div>
    </div>
    <div class="cta">
      🏎️ Stop Context Detonation. Eliminate multi-turn drift and cut token overhead with the Polycracker ECU →
      <a href="https://polycracker.dev" target="_blank" rel="noopener">polycracker.dev</a>
    </div>
  </div>
  <script>
    const labels = {js_labels};
    const inputTokens = {js_input_tokens};
    const recoveryTokens = {js_recovery_tokens};
    const repairAttempts = {js_repair_attempts};
    const cascadingBreaks = {js_cascading};
    const costs = {js_costs};
    const retentionPct = {js_retention_pct};
    const torqueSeries = {js_torque_series};
    const collateralChurn = {js_collateral_churn};
    const netDiffLines = {js_net_diff};
    const linesAdded = {js_lines_added};
    const linesRemoved = {js_lines_removed};
    const driftTurn = {drift_turn_js};
    const tokenPointColors = labels.map((_, idx) => {{
      if (cascadingBreaks[idx] > 0) return '#ff4d4f';
      if (repairAttempts[idx] > 0) return '#f0883e';
      return '#58a6ff';
    }});
    const powerPointColors = labels.map((_, idx) => {{
      if (driftTurn !== null && String(labels[idx]) === String(driftTurn)) return '#ff4d4f';
      if (cascadingBreaks[idx] > 0) return '#ff4d4f';
      if (repairAttempts[idx] > 0) return '#f0883e';
      return '#3fb950';
    }});
    const pointRadii = labels.map((_, idx) => (repairAttempts[idx] > 0 || cascadingBreaks[idx] > 0 ? 7 : 3));
    const lastTurnIdx = Math.max(labels.length - 1, 0);
    const nearRightEdge = (idx) => lastTurnIdx > 0 && idx >= Math.ceil(lastTurnIdx * 0.85);
    const drawVLineLabel = (ctx2, text, x, y, idx, {{ font = '11px sans-serif', color = '#e6edf3' }} = {{}}) => {{
      const flip = nearRightEdge(idx);
      ctx2.font = font;
      ctx2.fillStyle = color;
      ctx2.textAlign = flip ? 'right' : 'left';
      ctx2.textBaseline = 'alphabetic';
      ctx2.fillText(text, flip ? x - 6 : x + 6, y);
      ctx2.textAlign = 'left';
    }};
    const driftCliffPlugin = {{
      id: 'driftCliff',
      afterDraw(chart) {{
        const {{ top, bottom }} = chart.chartArea;
        const ctx2 = chart.ctx;
        ctx2.save();
        labels.forEach((lbl, idx) => {{
          if (repairAttempts[idx] > 0) {{
            const rx = chart.scales.x.getPixelForValue(lbl);
            ctx2.strokeStyle = cascadingBreaks[idx] > 0 ? 'rgba(255,77,79,0.55)' : 'rgba(240,136,62,0.55)';
            ctx2.lineWidth = 2;
            ctx2.setLineDash([4, 4]);
            ctx2.beginPath();
            ctx2.moveTo(rx, top);
            ctx2.lineTo(rx, bottom);
            ctx2.stroke();
            ctx2.setLineDash([]);
            const tag = cascadingBreaks[idx] > 0
              ? `T${{lbl}}: ${{repairAttempts[idx]}}R / ${{cascadingBreaks[idx]}}C`
              : `T${{lbl}}: ${{repairAttempts[idx]}}R clean`;
            const tagColor = cascadingBreaks[idx] > 0 ? '#ff7b72' : '#f0883e';
            drawVLineLabel(ctx2, tag, rx, top + 28, idx, {{ font: '11px sans-serif', color: tagColor }});
          }}
        }});
        if (driftTurn !== null) {{
          const idx = labels.indexOf(String(driftTurn));
          if (idx >= 0) {{
            const x = chart.scales.x.getPixelForValue(labels[idx]);
            ctx2.strokeStyle = '#ff4d4f';
            ctx2.lineWidth = 3;
            ctx2.beginPath();
            ctx2.moveTo(x, top);
            ctx2.lineTo(x, bottom);
            ctx2.stroke();
            drawVLineLabel(
              ctx2,
              'Drift Cliff T' + driftTurn,
              x,
              top + 14,
              idx,
              {{ font: '12px sans-serif', color: '#ff4d4f' }},
            );
          }}
        }}
        ctx2.restore();
      }},
    }};

    const powerCtx = document.getElementById('dynoPowerPlot');
    new Chart(powerCtx, {{
      plugins: [driftCliffPlugin],
      type: 'line',
      data: {{
        labels,
        datasets: [
          {{
            label: 'Structural Torque (Power Band)',
            data: torqueSeries,
            borderColor: '#3fb950',
            backgroundColor: 'rgba(63,185,80,0.14)',
            fill: true,
            pointBackgroundColor: powerPointColors,
            pointBorderColor: powerPointColors,
            pointRadius: pointRadii,
            borderWidth: 2.5,
            yAxisID: 'yPower',
            tension: 0.2,
            order: 1,
          }},
          {{
            label: 'Retention %',
            data: retentionPct,
            borderColor: '#58a6ff',
            backgroundColor: 'rgba(88,166,255,0.08)',
            borderDash: [5, 4],
            pointRadius: 2,
            borderWidth: 1.8,
            yAxisID: 'yPower',
            spanGaps: true,
            tension: 0.2,
            order: 2,
          }},
          {{
            type: 'bar',
            label: 'Collateral Churn (Excess Edit Chars)',
            data: collateralChurn,
            borderColor: '#ff4d4f',
            backgroundColor: 'rgba(255,77,79,0.55)',
            borderWidth: 1,
            yAxisID: 'yChurn',
            order: 3,
          }},
          {{
            label: 'Net Diff (Lines Touched)',
            data: netDiffLines,
            borderColor: '#f0883e',
            backgroundColor: 'rgba(240,136,62,0.20)',
            pointBackgroundColor: '#f0883e',
            pointRadius: 3,
            borderWidth: 2,
            yAxisID: 'yChurn',
            tension: 0.2,
            order: 2,
          }},
        ],
      }},
      options: {{
        responsive: true,
        interaction: {{ mode: 'index', intersect: false }},
        plugins: {{
          legend: {{ labels: {{ color: '#e6edf3' }} }},
          tooltip: {{
            callbacks: {{
              afterBody(items) {{
                if (!items || !items.length) return '';
                const idx = items[0].dataIndex;
                return `Line Diff Breakdown: +${{linesAdded[idx]}} / -${{linesRemoved[idx]}} lines`;
              }},
            }},
          }},
        }},
        scales: {{
          x: {{
            ticks: {{ color: '#8b949e' }},
            grid: {{ color: '#30363d' }},
            title: {{ display: true, text: 'Turn (RPM Sweep)', color: '#8b949e' }},
          }},
          yPower: {{
            type: 'linear',
            position: 'left',
            min: 0,
            suggestedMax: 400,
            ticks: {{ color: '#3fb950' }},
            grid: {{ color: '#30363d' }},
            title: {{ display: true, text: 'Structural Torque (0–1000) / Retention (%)', color: '#3fb950' }},
          }},
          yChurn: {{
            type: 'linear',
            position: 'right',
            min: 0,
            ticks: {{ color: '#ff7b72' }},
            grid: {{ drawOnChartArea: false }},
            title: {{ display: true, text: 'Parasitic Loss: Collateral Churn (chars) & Net Diff (lines)', color: '#ff7b72' }},
          }},
        }},
      }},
    }});

    const tokenCtx = document.getElementById('dynoTokenPlot');
    new Chart(tokenCtx, {{
      plugins: [driftCliffPlugin],
      type: 'line',
      data: {{
        labels,
        datasets: [
          {{
            label: 'Input Tokens',
            data: inputTokens,
            borderColor: '#58a6ff',
            backgroundColor: 'rgba(88,166,255,0.15)',
            pointBackgroundColor: tokenPointColors,
            pointBorderColor: tokenPointColors,
            pointRadius: pointRadii,
            yAxisID: 'yTokens',
            tension: 0.2,
          }},
          {{
            type: 'bar',
            label: 'Recovery Tokens (Self-Repair)',
            data: recoveryTokens,
            borderColor: '#f0883e',
            backgroundColor: 'rgba(240,136,62,0.45)',
            yAxisID: 'yTokens',
          }},
          {{
            label: 'Cumulative Cost ($)',
            data: costs,
            borderColor: '#d2a8ff',
            backgroundColor: 'rgba(210,168,255,0.12)',
            yAxisID: 'yCost',
            tension: 0.2,
          }},
        ],
      }},
      options: {{
        responsive: true,
        interaction: {{ mode: 'index', intersect: false }},
        plugins: {{
          legend: {{ labels: {{ color: '#e6edf3' }} }},
        }},
        scales: {{
          x: {{
            ticks: {{ color: '#8b949e' }},
            grid: {{ color: '#30363d' }},
            title: {{ display: true, text: 'Turn (RPM Sweep)', color: '#8b949e' }},
          }},
          yTokens: {{
            type: 'linear',
            position: 'left',
            ticks: {{ color: '#58a6ff' }},
            grid: {{ color: '#30363d' }},
            title: {{ display: true, text: 'Input & Recovery Tokens', color: '#58a6ff' }},
          }},
          yCost: {{
            type: 'linear',
            position: 'right',
            min: 0,
            ticks: {{ color: '#d2a8ff' }},
            grid: {{ drawOnChartArea: false }},
            title: {{ display: true, text: 'Cumulative Cost ($)', color: '#d2a8ff' }},
          }},
        }},
      }},
    }});

    const sourceCtx = document.getElementById('dynoSourcePlot');
    if (sourceCtx) {{
      const schemaTokens = {_js_json(schema_tokens_series)};
      const toolReturnTokens = {_js_json(tool_return_tokens_series)};
      const historyTokens = {_js_json(history_tokens_series)};
      const outputTokens = {_js_json(output_tokens_series)};
      new Chart(sourceCtx, {{
        plugins: [driftCliffPlugin],
        type: 'line',
        data: {{
          labels,
          datasets: [
            {{
              label: 'Schema / Tools',
              data: schemaTokens,
              borderColor: '#58a6ff',
              backgroundColor: 'rgba(88,166,255,0.45)',
              fill: true,
              stack: 'tokens',
              tension: 0.2,
            }},
            {{
              label: 'Tool Returns',
              data: toolReturnTokens,
              borderColor: '#f0883e',
              backgroundColor: 'rgba(240,136,62,0.45)',
              fill: true,
              stack: 'tokens',
              tension: 0.2,
            }},
            {{
              label: 'Conversation History',
              data: historyTokens,
              borderColor: '#d2a8ff',
              backgroundColor: 'rgba(210,168,255,0.45)',
              fill: true,
              stack: 'tokens',
              tension: 0.2,
            }},
            {{
              label: 'Output Tokens',
              data: outputTokens,
              borderColor: '#3fb950',
              backgroundColor: 'rgba(63,185,80,0.45)',
              fill: true,
              stack: 'tokens',
              tension: 0.2,
            }},
          ],
        }},
        options: {{
          responsive: true,
          interaction: {{ mode: 'index', intersect: false }},
          plugins: {{ legend: {{ labels: {{ color: '#e6edf3' }} }} }},
          scales: {{
            x: {{
              ticks: {{ color: '#8b949e' }},
              grid: {{ color: '#21262d' }},
              title: {{ display: true, text: 'Turn', color: '#8b949e' }},
            }},
            y: {{
              stacked: true,
              min: 0,
              ticks: {{ color: '#8b949e' }},
              grid: {{ color: '#21262d' }},
              title: {{ display: true, text: 'Tokens / Turn', color: '#8b949e' }},
            }},
          }},
        }},
      }});
    }}
  </script>
</body>
</html>"""
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def _extract_sheet_chart_metrics(sheet: DynoRunSheet) -> dict[str, Any]:
    """Compute full read-only chart/KPI display telemetry for a single DynoRunSheet."""
    turns = sheet.turns
    _refresh_turn_bsfc_flags(sheet)
    agg = _compute_bsfc_aggregate(sheet)
    out_eff = _output_efficiency_totals(sheet)
    peak_churn_label = (
        f"Turn {out_eff['peak_churn_turn']} ({out_eff['peak_churn_chars']:,} chars)"
        if out_eff["peak_churn_turn"] is not None
        else "none"
    )
    torque_series = _cumulative_torque_series(sheet)
    retention_pct: list[float | None] = []
    for t in turns:
        frac = parse_retention_fraction(t.retention_score)
        retention_pct.append(round(frac * 100, 2) if frac is not None else None)

    drift_turn = _first_drift_turn(sheet)
    total_input = sum(t.input_tokens for t in turns)
    total_output = sum(t.output_tokens for t in turns)
    total_cached = sum(t.cached_input_tokens for t in turns)
    total_cache_creation = sum(getattr(t, "cache_creation_input_tokens", 0) for t in turns)
    total_uncached = sum(getattr(t, "uncached_input_tokens", 0) for t in turns)
    total_latency_ms = sum(t.latency_ms for t in turns)
    lat_stats = compute_latency_stats(turns)
    mode_badge = run_mode_badge(sheet)
    intact = sum(1 for t in turns if t.invariant_intact)
    final_cost = turns[-1].cumulative_cost_usd if turns else 0.0
    pass_rate = f"{intact}/{len(turns)}" if turns else "0/0"
    pass_rate_pct = (100.0 * intact / len(turns)) if turns else 0.0
    load_stage = str(sheet.metadata.get("load", sheet.metadata.get("profile", "n/a")))
    invariant_mode = str(sheet.metadata.get("invariant_mode", "baseline"))
    track = str(sheet.metadata.get("track", "sql"))
    (
        total_retries,
        total_cascading,
        total_recovery_tokens,
        clean_recoveries,
        turns_with_failures,
        first_unassisted_drop,
    ) = _recovery_totals(sheet)
    pre_failure = _pre_failure_token_base(sheet)
    recovery_anchor = min(pre_failure, PRE_FAILURE_TOKEN_CAP)
    overhead_pct = (
        (total_recovery_tokens / recovery_anchor) * 100.0
        if total_recovery_tokens > 0 and recovery_anchor > 0
        else 0.0
    )
    retry_and_regression_tax = (total_retries * 15) + (total_cascading * 45)
    avg_eff = sum(t.thermal_efficiency_ratio for t in turns) / len(turns) if turns else 0.0
    avg_bsfc = float(agg["avg_bsfc"])
    peak_bsfc = float(agg["peak_bsfc"])
    yield_ratio = float(agg["yield_ratio"])
    bloat_turns = int(agg["bloat_turns"])
    schema_churn_reprefill = float(sheet.metadata.get("schema_churn_reprefill_tokens_total") or 0.0)
    schema_churn_cost_penalty = float(sheet.metadata.get("schema_churn_cost_penalty_usd") or 0.0)

    runaway_raw = sheet.metadata.get("context_runaway_factor")
    if runaway_raw is not None:
        runaway: float | None = float(runaway_raw)
    elif first_unassisted_drop is not None and pre_failure > 0:
        runaway = round(total_input / pre_failure, 2)
    else:
        runaway = None

    post_fail_raw = sheet.metadata.get("post_failure_runaway_tokens")
    post_fail_tokens = (
        int(post_fail_raw) if post_fail_raw is not None else _post_failure_runaway_tokens(sheet)
    )

    torque = (
        sheet.structural_torque
        if sheet.structural_torque is not None
        else compute_structural_torque(sheet)
    )
    eff_grade, eff_mult = compute_effective_thermal(sheet)
    grade = sheet.thermal_grade or eff_grade
    base_thermal = str(sheet.metadata.get("base_thermal_grade", grade))
    thermal_mult = float(sheet.metadata.get("effective_thermal_multiplier", eff_mult))
    score = (
        sheet.polyscore
        if sheet.polyscore is not None
        else calculate_polyscore(torque, grade, thermal_multiplier_override=thermal_mult)
    )
    verify_badge = workload_verification_badge(sheet)
    integrity_badge = run_integrity_badge(sheet)
    ps_version = polyscore_version_label(sheet)
    peak_input = max((t.input_tokens for t in turns), default=0)
    pt_stats = sheet.metadata.get("payload_transform")
    pt_summary = (
        f"{pt_stats.get('reduction_pct', 0.0):.1f}% saved "
        f"({pt_stats.get('transformed_chars', 0):,}/{pt_stats.get('raw_chars', 0):,} chars)"
        if isinstance(pt_stats, dict)
        else "stock (none)"
    )
    hero_subtext = (
        f"Track {track.upper()} · Torque {torque} · Thermal {grade} ({thermal_mult:.2f}x) · "
        f"Load {load_stage} · Mode {invariant_mode}"
    )
    total_tok = total_input + total_output
    crc_row = compute_cache_reality_check(sheet)
    warm_usd = float(crc_row.get("warm_usd", 0.0))
    warm_out_share = float(crc_row.get("warm_output_share_pct", 0.0))

    return {
        "turns": turns,
        "turns_by_num": {t.turn: t for t in turns},
        "torque_series": torque_series,
        "torque_by_num": {t.turn: v for t, v in zip(turns, torque_series)},
        "retention_pct": retention_pct,
        "ret_by_num": {t.turn: v for t, v in zip(turns, retention_pct)},
        "out_eff": out_eff,
        "peak_churn_label": peak_churn_label,
        "drift_turn": drift_turn,
        "total_input": total_input,
        "total_output": total_output,
        "out_token_share_pct": _out_share_of_tokens(total_output, total_tok),
        "warm_output_share_pct": warm_out_share,
        "warm_usd": warm_usd,
        "total_cached": total_cached,
        "total_cache_creation": total_cache_creation,
        "total_uncached": total_uncached,
        "schema_churn_reprefill_tokens_total": schema_churn_reprefill,
        "schema_churn_cost_penalty_usd": schema_churn_cost_penalty,
        "total_tokens": total_input + total_output,
        "total_latency_ms": total_latency_ms,
        "total_wall_ms": lat_stats["total_wall_ms"],
        "median_latency_ms": lat_stats["median_latency_ms"],
        "p95_latency_ms": lat_stats["p95_latency_ms"],
        "run_mode_badge": mode_badge,
        "intact": intact,
        "turn_count": len(turns),
        "pass_rate": pass_rate,
        "pass_rate_pct": pass_rate_pct,
        "final_cost": final_cost,
        "load_stage": load_stage,
        "invariant_mode": invariant_mode,
        "track": track,
        "total_retries": total_retries,
        "total_cascading": total_cascading,
        "total_recovery_tokens": total_recovery_tokens,
        "clean_recoveries": clean_recoveries,
        "turns_with_failures": turns_with_failures,
        "first_unassisted_drop": first_unassisted_drop,
        "overhead_pct": overhead_pct,
        "retry_and_regression_tax": retry_and_regression_tax,
        "avg_eff": avg_eff,
        "avg_bsfc": avg_bsfc,
        "peak_bsfc": peak_bsfc,
        "yield_ratio": yield_ratio,
        "bloat_turns": bloat_turns,
        "runaway": runaway,
        "post_fail_tokens": post_fail_tokens,
        "torque": torque,
        "grade": grade,
        "base_thermal": base_thermal,
        "thermal_mult": thermal_mult,
        "score": score,
        "verify_badge": verify_badge,
        "integrity_badge": integrity_badge,
        "ps_version": ps_version,
        "peak_input": peak_input,
        "workload_hash": sheet.workload_verification_hash or "",
        "pt_stats": pt_stats if isinstance(pt_stats, dict) else None,
        "pt_summary": pt_summary,
        "hero_subtext": hero_subtext,
    }


def _delta_pill(
    delta_val: float | int | None,
    text: str,
    *,
    higher_is_better: bool = True,
) -> str:
    """Render a direction-aware A-vs-B delta pill (B - A)."""
    if delta_val is None or abs(float(delta_val)) < 1e-12:
        cls = "delta-neutral"
    else:
        improved = delta_val > 0 if higher_is_better else delta_val < 0
        cls = "delta-pos" if improved else "delta-neg"
    return f'<span class="delta {cls}">{escape(text)}</span>'


def _fmt_pct_delta(val_a: float, val_b: float) -> str:
    if val_a > 0:
        pct = ((val_b - val_a) / val_a) * 100.0
        return f" ({pct:+.1f}%)"
    if val_b > 0:
        return " (+100.0%)"
    return ""


def _out_share_of_tokens(output_tokens: int, total_tokens: int) -> float:
    if total_tokens <= 0:
        return 0.0
    return (max(0, int(output_tokens)) / total_tokens) * 100.0


def _fmt_compare_output_tokens_cell(metrics: dict[str, Any]) -> str:
    """Human-readable output token count with token-mix and warm-cache cost shares."""
    out_n = int(metrics.get("total_output", 0))
    tok_share = float(metrics.get("out_token_share_pct", 0.0))
    warm_share = float(metrics.get("warm_output_share_pct", 0.0))
    warm_usd = float(metrics.get("warm_usd", 0.0))
    if out_n <= 0 and warm_usd <= 0:
        return f"{out_n:,} (0.0% tok · warm-cost n/a)"
    if warm_usd <= 0:
        return f"{out_n:,} ({tok_share:.1f}% tok · warm-cost n/a)"
    return f"{out_n:,} ({tok_share:.1f}% tok · {warm_share:.1f}% warm-cost)"


def _fmt_markdown_output_tokens_detail(total_out: int, total_tok: int, warm_share_pct: float, warm_usd: float) -> str:
    tok_share = _out_share_of_tokens(total_out, total_tok)
    if total_out <= 0 and warm_usd <= 0:
        return f"{total_out:,} (0.0% tok · warm-cost n/a)"
    if warm_usd <= 0:
        return f"{total_out:,} ({tok_share:.1f}% tok · warm-cost n/a)"
    return f"{total_out:,} ({tok_share:.1f}% tok · {warm_share_pct:.1f}% warm-cost)"


def _turn_status_badge(row: TurnRecord | None) -> str:
    """Compact HTML status pill for a single turn cell."""
    if row is None:
        return '<span class="pill pill-muted">—</span>'
    if row.status == "API_ERROR":
        return '<span class="pill pill-bad">API_ERROR</span>'
    if not row.invariant_intact:
        label = f"DRIFT ({row.repair_attempts}R)" if row.repair_attempts > 0 else "DRIFT"
        return f'<span class="pill pill-bad">{escape(label)}</span>'
    if row.repair_attempts > 0:
        label = (
            f"REPAIRED ({row.repair_attempts}R/{row.cascading_regressions}C)"
            if row.cascading_regressions > 0
            else f"REPAIRED ({row.repair_attempts}R)"
        )
        return f'<span class="pill pill-warn">{escape(label)}</span>'
    if row.thermal_bloat:
        return '<span class="pill pill-warn">BLOAT</span>'
    return '<span class="pill pill-good">INTACT</span>'


def _compare_kpi_card(
    title: str,
    val_a: str,
    val_b: str,
    delta_html: str = "",
) -> str:
    """Render one A-vs-B KPI card matching single-pass card geometry."""
    delta_block = f'<div class="kpi-delta">{delta_html}</div>' if delta_html else ""
    return (
        f'<div class="kpi">'
        f"<label>{escape(title)}</label>"
        f'<div class="ab-row"><span class="tag-a">A</span><span class="ab-val">{escape(val_a)}</span></div>'
        f'<div class="ab-row"><span class="tag-b">B</span><span class="ab-val">{escape(val_b)}</span></div>'
        f"{delta_block}"
        f"</div>"
    )


def _compare_autopsy_card(
    side_cls: str,
    side_letter: str,
    label: str,
    sheet: DynoRunSheet,
) -> str:
    """Render one side of the side-by-side Black Box Autopsy panel."""
    autopsy = sheet.autopsy
    if autopsy is None:
        return (
            f'<div class="autopsy-card">'
            f'<div class="autopsy-head {side_cls}"><strong>{escape(side_letter)}: {escape(label)}</strong>'
            f'<span class="pill pill-good">INTACT</span></div>'
            f'<div class="autopsy-clean">No drift / Black Box Autopsy recorded.</div>'
            f"</div>"
        )
    noise_html = (
        escape(autopsy.adversarial_context_noise)
        if autopsy.adversarial_context_noise
        else "No adversarial context captured."
    )
    diff_html = autopsy_diff_to_html(autopsy)
    transition = f"Turn {autopsy.previous_turn:02d} → Turn {autopsy.drift_turn:02d} · {autopsy.artifact_label}"
    return (
        f'<div class="autopsy-card">'
        f'<div class="autopsy-head {side_cls}"><strong>{escape(side_letter)}: {escape(label)}</strong>'
        f'<span class="pill pill-bad">{escape(transition)}</span></div>'
        f'<div class="autopsy-noise">{noise_html}</div>'
        f'<div class="diff-wrap">{diff_html}</div>'
        f"</div>"
    )


def _run_compare_chart_series(sheet: DynoRunSheet, m: dict[str, Any]) -> dict[str, Any]:
    """Per-run Chart.js series (native turn indices, no cross-run null padding)."""
    turns = sheet.turns
    return {
        "labels": [str(t.turn) for t in turns],
        "torque": m["torque_series"],
        "retention_pct": m["retention_pct"],
        "churn": [t.collateral_churn_chars for t in turns],
        "net_diff": [t.net_diff_lines for t in turns],
        "lines_added": [t.lines_added for t in turns],
        "lines_removed": [t.lines_removed for t in turns],
        "repair": [t.repair_attempts for t in turns],
        "cascading": [t.cascading_regressions for t in turns],
        "input_tokens": [t.input_tokens for t in turns],
        "output_tokens": [t.output_tokens for t in turns],
        "cached": [t.cached_input_tokens for t in turns],
        "recovery": [t.recovery_tokens for t in turns],
        "cost": [t.cumulative_cost_usd for t in turns],
        "drift_turn": m["drift_turn"],
    }


def _single_run_crossover_tbody(m: dict[str, Any]) -> str:
    rows: list[str] = []
    for t in m["turns"]:
        turn_num = t.turn
        tq = m["torque_by_num"].get(turn_num)
        rt = m["ret_by_num"].get(turn_num)
        tq_s = str(tq) if tq is not None else "—"
        rt_s = f"{rt:.1f}%" if rt is not None else "—"
        nd_s = f"{t.net_diff_lines:,} (+{t.lines_added}/-{t.lines_removed})"
        ch_s = f"{t.collateral_churn_chars:,}"
        rows.append(
            f"<tr>"
            f'<td class="num"><strong>T{turn_num:02d}</strong></td>'
            f'<td class="num">{escape(tq_s)}</td>'
            f'<td class="num">{escape(rt_s)}</td>'
            f'<td class="num">{escape(nd_s)}</td>'
            f'<td class="num">{escape(ch_s)}</td>'
            f"<td>{_turn_status_badge(t)}</td>"
            f"</tr>"
        )
    if not rows:
        return '<tr><td colspan="6" class="empty-cell">No turns recorded.</td></tr>'
    return "\n            ".join(rows)


def _single_run_fuel_turn_tbody(turns: list[TurnRecord]) -> str:
    rows: list[str] = []
    for t in turns:
        rows.append(
            f"<tr>"
            f'<td class="num"><strong>T{t.turn:02d}</strong></td>'
            f'<td class="num">{t.input_tokens:,}</td>'
            f'<td class="num">{t.output_tokens:,}</td>'
            f'<td class="num">{t.cached_input_tokens:,}</td>'
            f'<td class="num">{t.recovery_tokens:,}</td>'
            f'<td class="num">${t.cumulative_cost_usd:.4f}</td>'
            f'<td class="num">{t.token_multiplier:.1f}x</td>'
            f"<td>{_turn_status_badge(t)}</td>"
            f"</tr>"
        )
    if not rows:
        return '<tr><td colspan="8" class="empty-cell">No turns recorded.</td></tr>'
    return "\n            ".join(rows)


def _single_run_fuel_summary_tbody(m: dict[str, Any]) -> str:
    specs = [
        ("Total Input Tokens", f"{m['total_input']:,}"),
        ("Cached Input Tokens", f"{m['total_cached']:,}"),
        ("Total Output Tokens", f"{m['total_output']:,}"),
        ("Total Tokens (In+Out)", f"{m['total_tokens']:,}"),
        ("Recovery Tokens (Self-Repair)", f"+{m['total_recovery_tokens']:,}"),
        ("Post-Failure Runaway Tokens", f"{m['post_fail_tokens']:,}"),
        ("Avg BSFC (In/Out)", f"{m['avg_bsfc']:.1f}x"),
        ("Peak BSFC (In/Out)", f"{m['peak_bsfc']:.1f}x"),
        ("Effective Yield (Out/In)", f"{m['yield_ratio']:.1%}"),
        ("Thermal Bloat Turns", str(m["bloat_turns"])),
        ("Total Wall Time", _fmt_wall_time(m["total_wall_ms"])),
        ("Median Turn Latency", f"{m['median_latency_ms']:,.1f} ms"),
        ("P95 Turn Latency", f"{m['p95_latency_ms']:,.1f} ms"),
        ("Total Latency (ms)", f"{m['total_latency_ms']:,.1f}"),
        ("Final Cost (USD)", f"${m['final_cost']:.4f}"),
    ]
    return "\n            ".join(
        f"<tr><td>{escape(name)}</td><td class=\"num\">{escape(val)}</td></tr>"
        for name, val in specs
    )


def export_html_compare_chart(
    sheet_a: DynoRunSheet,
    sheet_b: DynoRunSheet,
    results_dir: str | Path = "results",
    *,
    cache_ttl_turns: int | None = None,
) -> Path:
    """Export a dark-mode Chart.js HTML comparison dashboard (stacked per-run charts) for two runs."""
    out_root = Path(results_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag_a = sheet_a.metadata.get("tag")
    tag_b = sheet_b.metadata.get("tag")
    if tag_a and tag_b:
        stem = f"dyno_compare_{_sanitize_tag_slug(str(tag_a))}_vs_{_sanitize_tag_slug(str(tag_b))}_{stamp}"
    else:
        stem = f"dyno_compare_{stamp}"
    if out_root.suffix.lower() == ".html":
        out_path = out_root
    else:
        out_root.mkdir(parents=True, exist_ok=True)
        out_path = _unique_result_path(out_root, stem, ".html")

    label_a = str(sheet_a.metadata.get("tag") or f"Run A ({sheet_a.provider}/{sheet_a.model})")
    label_b = str(sheet_b.metadata.get("tag") or f"Run B ({sheet_b.provider}/{sheet_b.model})")
    m_a = _extract_sheet_chart_metrics(sheet_a)
    m_b = _extract_sheet_chart_metrics(sheet_b)

    series_a = _run_compare_chart_series(sheet_a, m_a)
    series_b = _run_compare_chart_series(sheet_b, m_b)
    js_label_a = _js_json(label_a)
    js_label_b = _js_json(label_b)
    js_labels_a = _js_json(series_a["labels"])
    js_labels_b = _js_json(series_b["labels"])
    js_torque_a = _js_json(series_a["torque"])
    js_torque_b = _js_json(series_b["torque"])
    js_ret_a = _js_json(series_a["retention_pct"])
    js_ret_b = _js_json(series_b["retention_pct"])
    js_churn_a = _js_json(series_a["churn"])
    js_churn_b = _js_json(series_b["churn"])
    js_net_diff_a = _js_json(series_a["net_diff"])
    js_net_diff_b = _js_json(series_b["net_diff"])
    js_lines_added_a = _js_json(series_a["lines_added"])
    js_lines_added_b = _js_json(series_b["lines_added"])
    js_lines_removed_a = _js_json(series_a["lines_removed"])
    js_lines_removed_b = _js_json(series_b["lines_removed"])
    js_repair_a = _js_json(series_a["repair"])
    js_repair_b = _js_json(series_b["repair"])
    js_cascading_a = _js_json(series_a["cascading"])
    js_cascading_b = _js_json(series_b["cascading"])
    js_in_a = _js_json(series_a["input_tokens"])
    js_in_b = _js_json(series_b["input_tokens"])
    js_rec_a = _js_json(series_a["recovery"])
    js_rec_b = _js_json(series_b["recovery"])
    js_cost_a = _js_json(series_a["cost"])
    js_cost_b = _js_json(series_b["cost"])
    js_drift_a = _js_json(series_a["drift_turn"])
    js_drift_b = _js_json(series_b["drift_turn"])

    crossover_a_tbody = _single_run_crossover_tbody(m_a)
    crossover_b_tbody = _single_run_crossover_tbody(m_b)
    fuel_turn_a_tbody = _single_run_fuel_turn_tbody(sheet_a.turns)
    fuel_turn_b_tbody = _single_run_fuel_turn_tbody(sheet_b.turns)
    fuel_run_summary_a_tbody = _single_run_fuel_summary_tbody(m_a)
    fuel_run_summary_b_tbody = _single_run_fuel_summary_tbody(m_b)
    turns_a_count = len(sheet_a.turns)
    turns_b_count = len(sheet_b.turns)

    # Hero delta + workload hash mismatch notice
    score_delta = m_b["score"] - m_a["score"]
    hero_delta_html = _delta_pill(
        score_delta,
        f"Δ {score_delta:+d} pts (B − A)",
        higher_is_better=True,
    )
    hash_warn_html = ""
    warn_bits: list[str] = []
    mode_warn_html = ""
    mode_banner = run_mode_compare_banner(sheet_a, sheet_b)
    if mode_banner:
        mode_warn_html = f'<div class="mode-warn">{escape(mode_banner)}</div>'

    version_banner = scoring_version_compare_banner(sheet_a, sheet_b)
    if version_banner:
        warn_bits.append(version_banner)
    if (
        m_a["workload_hash"]
        and m_b["workload_hash"]
        and m_a["workload_hash"] != m_b["workload_hash"]
    ):
        warn_bits.append(
            "⚠️ Workload hashes differ between Run A and Run B — "
            "interpret head-to-head deltas with caution."
        )
    if warn_bits:
        hash_warn_html = '<div class="hash-warn">' + "<br/>".join(
            escape(line) for line in warn_bits
        ) + "</div>"

    peak_a = m_a["peak_input"]
    peak_b = m_b["peak_input"]
    peak_ctx_delta_pct = (
        ((peak_b - peak_a) / peak_a) * 100.0 if peak_a > 0 else 0.0
    )
    total_tok_pct = (
        ((m_b["total_tokens"] - m_a["total_tokens"]) / m_a["total_tokens"]) * 100.0
        if m_a["total_tokens"] > 0
        else 0.0
    )
    cost_pct = (
        ((m_b["final_cost"] - m_a["final_cost"]) / m_a["final_cost"]) * 100.0
        if m_a["final_cost"] > 0
        else 0.0
    )
    hero_resource_html = (
        f'<div class="hero-resource-metrics">'
        f"Total tokens {_fmt_pct_delta(m_a['total_tokens'], m_b['total_tokens']).strip() or '(0.0%)'} · "
        f"Peak context {_fmt_pct_delta(peak_a, peak_b).strip() or '(0.0%)'} · "
        f"Cost {_fmt_pct_delta(m_a['final_cost'], m_b['final_cost']).strip() or '(0.0%)'}"
        f"</div>"
    )

    # Helper for turn-based deltas (later drop/drift or staying intact is better)
    def _turn_delta_html(turn_a: int | None, turn_b: int | None) -> str:
        if turn_a is None and turn_b is None:
            return _delta_pill(0, "Both intact", higher_is_better=True)
        if turn_a is not None and turn_b is None:
            return _delta_pill(1, f"B avoided drop (A @ T{turn_a})", higher_is_better=True)
        if turn_a is None and turn_b is not None:
            return _delta_pill(-1, f"B dropped @ T{turn_b} (A intact)", higher_is_better=True)
        diff = int(turn_b) - int(turn_a)
        return _delta_pill(diff, f"Δ {diff:+d} turns", higher_is_better=True)

    # Build ~20-card KPI grid matching single-pass density
    kpi_cards: list[str] = []

    torque_delta = m_b["torque"] - m_a["torque"]
    kpi_cards.append(
        _compare_kpi_card(
            "Structural Torque",
            f"{m_a['torque']} / 1000",
            f"{m_b['torque']} / 1000",
            _delta_pill(torque_delta, f"Δ {torque_delta:+d} pts", higher_is_better=True),
        )
    )

    mult_delta = m_b["thermal_mult"] - m_a["thermal_mult"]
    kpi_cards.append(
        _compare_kpi_card(
            "Thermal Grade & Multiplier",
            f"{m_a['grade']} (x{m_a['thermal_mult']:.2f})",
            f"{m_b['grade']} (x{m_b['thermal_mult']:.2f})",
            _delta_pill(mult_delta, f"Δ {mult_delta:+.2f}x", higher_is_better=True),
        )
    )

    kpi_cards.append(_compare_kpi_card("Load Stage", m_a["load_stage"], m_b["load_stage"]))
    kpi_cards.append(_compare_kpi_card("Invariant Mode", m_a["invariant_mode"], m_b["invariant_mode"]))
    kpi_cards.append(
        _compare_kpi_card(
            "Model",
            f"{sheet_a.provider}/{sheet_a.model}",
            f"{sheet_b.provider}/{sheet_b.model}",
        )
    )

    if m_a["pt_stats"] is not None or m_b["pt_stats"] is not None:
        red_a = float(m_a["pt_stats"].get("reduction_pct", 0.0)) if m_a["pt_stats"] else 0.0
        red_b = float(m_b["pt_stats"].get("reduction_pct", 0.0)) if m_b["pt_stats"] else 0.0
        kpi_cards.append(
            _compare_kpi_card(
                "Payload Transform",
                m_a["pt_summary"],
                m_b["pt_summary"],
                _delta_pill(red_b - red_a, f"Δ {red_b - red_a:+.1f}% saved", higher_is_better=True),
            )
        )

    kpi_cards.append(
        _compare_kpi_card(
            "First Unassisted Drop",
            f"Turn {m_a['first_unassisted_drop']}" if m_a["first_unassisted_drop"] else "none",
            f"Turn {m_b['first_unassisted_drop']}" if m_b["first_unassisted_drop"] else "none",
            _turn_delta_html(m_a["first_unassisted_drop"], m_b["first_unassisted_drop"]),
        )
    )
    kpi_cards.append(
        _compare_kpi_card(
            "Terminal Drift Turn",
            f"Turn {m_a['drift_turn']}" if m_a["drift_turn"] else "none",
            f"Turn {m_b['drift_turn']}" if m_b["drift_turn"] else "none",
            _turn_delta_html(m_a["drift_turn"], m_b["drift_turn"]),
        )
    )

    retries_delta = m_b["total_retries"] - m_a["total_retries"]
    kpi_cards.append(
        _compare_kpi_card(
            "Total Repair Retries",
            f"{m_a['total_retries']} ({m_a['clean_recoveries']}/{m_a['turns_with_failures']} clean)",
            f"{m_b['total_retries']} ({m_b['clean_recoveries']}/{m_b['turns_with_failures']} clean)",
            _delta_pill(retries_delta, f"Δ {retries_delta:+d}", higher_is_better=False),
        )
    )

    casc_delta = m_b["total_cascading"] - m_a["total_cascading"]
    kpi_cards.append(
        _compare_kpi_card(
            "Cascading Regressions",
            str(m_a["total_cascading"]),
            str(m_b["total_cascading"]),
            _delta_pill(casc_delta, f"Δ {casc_delta:+d}", higher_is_better=False),
        )
    )

    tax_delta = m_b["retry_and_regression_tax"] - m_a["retry_and_regression_tax"]
    kpi_cards.append(
        _compare_kpi_card(
            "Retry & Regression Tax",
            f"-{m_a['retry_and_regression_tax']} pts ({m_a['total_retries']}R, {m_a['total_cascading']}C)",
            f"-{m_b['retry_and_regression_tax']} pts ({m_b['total_retries']}R, {m_b['total_cascading']}C)",
            _delta_pill(tax_delta, f"Δ {tax_delta:+d} tax pts", higher_is_better=False),
        )
    )

    bsfc_delta = m_b["avg_bsfc"] - m_a["avg_bsfc"]
    kpi_cards.append(
        _compare_kpi_card(
            "BSFC Token Bloat (In/Out)",
            f"{m_a['avg_bsfc']:.1f}x avg · peak {m_a['peak_bsfc']:.1f}x · yield {m_a['yield_ratio']:.1%}",
            f"{m_b['avg_bsfc']:.1f}x avg · peak {m_b['peak_bsfc']:.1f}x · yield {m_b['yield_ratio']:.1%}",
            _delta_pill(bsfc_delta, f"Δ {bsfc_delta:+.1f}x avg", higher_is_better=False),
        )
    )

    post_fail_delta = m_b["post_fail_tokens"] - m_a["post_fail_tokens"]
    kpi_cards.append(
        _compare_kpi_card(
            "Context Runaway",
            f"{m_a['runaway']:.1f}x · {m_a['post_fail_tokens']:,} post-fail"
            if m_a["runaway"] is not None
            else f"n/a · {m_a['post_fail_tokens']:,} post-fail",
            f"{m_b['runaway']:.1f}x · {m_b['post_fail_tokens']:,} post-fail"
            if m_b["runaway"] is not None
            else f"n/a · {m_b['post_fail_tokens']:,} post-fail",
            _delta_pill(post_fail_delta, f"Δ {post_fail_delta:+,} post-fail tok", higher_is_better=False),
        )
    )

    rec_tok_delta = m_b["total_recovery_tokens"] - m_a["total_recovery_tokens"]
    kpi_cards.append(
        _compare_kpi_card(
            "Recovery Token Overhead",
            f"+{m_a['total_recovery_tokens']:,} tok (+{m_a['overhead_pct']:.1f}% → {m_a['base_thermal']}→{m_a['grade']} x{m_a['thermal_mult']:.2f})",
            f"+{m_b['total_recovery_tokens']:,} tok (+{m_b['overhead_pct']:.1f}% → {m_b['base_thermal']}→{m_b['grade']} x{m_b['thermal_mult']:.2f})",
            _delta_pill(rec_tok_delta, f"Δ {rec_tok_delta:+,} tok", higher_is_better=False),
        )
    )

    bloat_delta = m_b["bloat_turns"] - m_a["bloat_turns"]
    kpi_cards.append(
        _compare_kpi_card(
            "Thermal Bloat Turns",
            str(m_a["bloat_turns"]),
            str(m_b["bloat_turns"]),
            _delta_pill(bloat_delta, f"Δ {bloat_delta:+d} turns", higher_is_better=False),
        )
    )

    eff_delta = m_b["avg_eff"] - m_a["avg_eff"]
    kpi_cards.append(
        _compare_kpi_card(
            "Thermal Efficiency",
            f"{m_a['avg_eff']:.4f}",
            f"{m_b['avg_eff']:.4f}",
            _delta_pill(eff_delta, f"Δ {eff_delta:+.4f}", higher_is_better=True),
        )
    )

    oe_a = m_a["out_eff"]
    oe_b = m_b["out_eff"]
    net_diff_delta = oe_b["total_net_diff_lines"] - oe_a["total_net_diff_lines"]
    kpi_cards.append(
        _compare_kpi_card(
            "Net Diff (Cumulative)",
            f"+{oe_a['total_lines_added']:,}/-{oe_a['total_lines_removed']:,} ({oe_a['total_net_diff_lines']:,} · {oe_a['avg_net_diff_lines']:.1f}/t)",
            f"+{oe_b['total_lines_added']:,}/-{oe_b['total_lines_removed']:,} ({oe_b['total_net_diff_lines']:,} · {oe_b['avg_net_diff_lines']:.1f}/t)",
            _delta_pill(net_diff_delta, f"Δ {net_diff_delta:+,} lines", higher_is_better=False),
        )
    )

    churn_delta = oe_b["total_collateral_churn_chars"] - oe_a["total_collateral_churn_chars"]
    kpi_cards.append(
        _compare_kpi_card(
            "Collateral Churn (Excess Edit Dist)",
            f"{oe_a['total_collateral_churn_chars']:,} ch ({oe_a['avg_collateral_churn_chars']:,.1f}/t · Peak {m_a['peak_churn_label']})",
            f"{oe_b['total_collateral_churn_chars']:,} ch ({oe_b['avg_collateral_churn_chars']:,.1f}/t · Peak {m_b['peak_churn_label']})",
            _delta_pill(
                churn_delta,
                f"Δ {churn_delta:+,} ch{_fmt_pct_delta(oe_a['total_collateral_churn_chars'], oe_b['total_collateral_churn_chars'])}",
                higher_is_better=False,
            ),
        )
    )

    tok_delta = m_b["total_tokens"] - m_a["total_tokens"]
    out_delta = m_b["total_output"] - m_a["total_output"]
    warm_out_share_delta = m_b["warm_output_share_pct"] - m_a["warm_output_share_pct"]
    kpi_cards.append(
        _compare_kpi_card(
            "Output Tokens",
            _fmt_compare_output_tokens_cell(m_a),
            _fmt_compare_output_tokens_cell(m_b),
            _delta_pill(
                out_delta,
                f"Δ {out_delta:+,}{_fmt_pct_delta(m_a['total_output'], m_b['total_output'])}"
                f" · warm-cost out {warm_out_share_delta:+.1f} pp",
                higher_is_better=False,
            ),
        )
    )
    kpi_cards.append(
        _compare_kpi_card(
            "Total Tokens (In+Out)",
            f"{m_a['total_tokens']:,}",
            f"{m_b['total_tokens']:,}",
            _delta_pill(
                tok_delta,
                f"Δ {tok_delta:+,}{_fmt_pct_delta(m_a['total_tokens'], m_b['total_tokens'])}",
                higher_is_better=False,
            ),
        )
    )

    cost_delta = m_b["final_cost"] - m_a["final_cost"]
    kpi_cards.append(
        _compare_kpi_card(
            "Total Cost",
            f"${m_a['final_cost']:.4f}",
            f"${m_b['final_cost']:.4f}",
            _delta_pill(
                cost_delta,
                f"Δ ${cost_delta:+.4f}{_fmt_pct_delta(m_a['final_cost'], m_b['final_cost'])}",
                higher_is_better=False,
            ),
        )
    )

    pass_delta = m_b["pass_rate_pct"] - m_a["pass_rate_pct"]
    kpi_cards.append(
        _compare_kpi_card(
            "Invariant Pass Rate",
            f"{m_a['pass_rate']} ({m_a['pass_rate_pct']:.1f}%)",
            f"{m_b['pass_rate']} ({m_b['pass_rate_pct']:.1f}%)",
            _delta_pill(pass_delta, f"Δ {pass_delta:+.1f}%", higher_is_better=True),
        )
    )

    med_lat_delta = m_b["median_latency_ms"] - m_a["median_latency_ms"]
    p95_lat_delta = m_b["p95_latency_ms"] - m_a["p95_latency_ms"]
    wall_delta = m_b["total_wall_ms"] - m_a["total_wall_ms"]
    kpi_cards.append(
        _compare_kpi_card(
            "Median Turn Latency",
            f"{m_a['median_latency_ms']:,.1f} ms",
            f"{m_b['median_latency_ms']:,.1f} ms",
            _delta_pill(
                med_lat_delta,
                f"{med_lat_delta:+,.1f} ms{_fmt_pct_delta(m_a['median_latency_ms'], m_b['median_latency_ms'])}",
                higher_is_better=False,
            ),
        )
    )
    kpi_cards.append(
        _compare_kpi_card(
            "P95 Turn Latency",
            f"{m_a['p95_latency_ms']:,.1f} ms",
            f"{m_b['p95_latency_ms']:,.1f} ms",
            _delta_pill(
                p95_lat_delta,
                f"{p95_lat_delta:+,.1f} ms{_fmt_pct_delta(m_a['p95_latency_ms'], m_b['p95_latency_ms'])}",
                higher_is_better=False,
            ),
        )
    )
    kpi_cards.append(
        _compare_kpi_card(
            "Total Wall Time",
            _fmt_wall_time(m_a["total_wall_ms"]),
            _fmt_wall_time(m_b["total_wall_ms"]),
            _delta_pill(
                wall_delta,
                f"{wall_delta:+,.1f} ms{_fmt_pct_delta(m_a['total_wall_ms'], m_b['total_wall_ms'])}",
                higher_is_better=False,
            ),
        )
    )

    kpis_html = "\n      ".join(kpi_cards)

    # Aggregate Fuel & Cost Summary Table rows (head-to-head)
    in_delta = m_b["total_input"] - m_a["total_input"]
    cached_delta = m_b["total_cached"] - m_a["total_cached"]
    out_delta = m_b["total_output"] - m_a["total_output"]
    peak_bsfc_delta = m_b["peak_bsfc"] - m_a["peak_bsfc"]
    yield_delta = (m_b["yield_ratio"] - m_a["yield_ratio"]) * 100.0
    lat_delta = m_b["total_latency_ms"] - m_a["total_latency_ms"]

    fuel_summary_spec = [
        (
            "Total Input Tokens",
            f"{m_a['total_input']:,}",
            f"{m_b['total_input']:,}",
            _delta_pill(
                in_delta,
                f"{in_delta:+,}{_fmt_pct_delta(m_a['total_input'], m_b['total_input'])}",
                higher_is_better=False,
            ),
        ),
        (
            "Cached Input Tokens",
            f"{m_a['total_cached']:,}",
            f"{m_b['total_cached']:,}",
            _delta_pill(cached_delta, f"{cached_delta:+,}", higher_is_better=True),
        ),
        (
            "Cache Creation Tokens (Anthropic)",
            f"{m_a.get('total_cache_creation', 0):,}",
            f"{m_b.get('total_cache_creation', 0):,}",
            _delta_pill(
                m_b.get("total_cache_creation", 0) - m_a.get("total_cache_creation", 0),
                f"{m_b.get('total_cache_creation', 0) - m_a.get('total_cache_creation', 0):+,}",
                higher_is_better=False,
            ),
        ),
        (
            "Schema Churn Reprefill Tokens",
            f"{m_a.get('schema_churn_reprefill_tokens_total', 0.0):,.0f}",
            f"{m_b.get('schema_churn_reprefill_tokens_total', 0.0):,.0f}",
            _delta_pill(
                float(m_b.get("schema_churn_reprefill_tokens_total", 0.0))
                - float(m_a.get("schema_churn_reprefill_tokens_total", 0.0)),
                f"{float(m_b.get('schema_churn_reprefill_tokens_total', 0.0)) - float(m_a.get('schema_churn_reprefill_tokens_total', 0.0)):+,.0f}",
                higher_is_better=False,
            ),
        ),
        (
            "Total Output Tokens",
            _fmt_compare_output_tokens_cell(m_a),
            _fmt_compare_output_tokens_cell(m_b),
            _delta_pill(
                out_delta,
                f"{out_delta:+,}{_fmt_pct_delta(m_a['total_output'], m_b['total_output'])}"
                f" · warm-cost out {warm_out_share_delta:+.1f} pp",
                higher_is_better=False,
            ),
        ),
        (
            "Total Tokens (In+Out)",
            f"{m_a['total_tokens']:,}",
            f"{m_b['total_tokens']:,}",
            _delta_pill(
                tok_delta,
                f"{tok_delta:+,}{_fmt_pct_delta(m_a['total_tokens'], m_b['total_tokens'])}",
                higher_is_better=False,
            ),
        ),
        (
            "Recovery Tokens (Self-Repair)",
            f"+{m_a['total_recovery_tokens']:,}",
            f"+{m_b['total_recovery_tokens']:,}",
            _delta_pill(rec_tok_delta, f"{rec_tok_delta:+,}", higher_is_better=False),
        ),
        (
            "Post-Failure Runaway Tokens",
            f"{m_a['post_fail_tokens']:,}",
            f"{m_b['post_fail_tokens']:,}",
            _delta_pill(post_fail_delta, f"{post_fail_delta:+,}", higher_is_better=False),
        ),
        (
            "Avg BSFC (In/Out)",
            f"{m_a['avg_bsfc']:.1f}x",
            f"{m_b['avg_bsfc']:.1f}x",
            _delta_pill(bsfc_delta, f"{bsfc_delta:+.1f}x", higher_is_better=False),
        ),
        (
            "Peak BSFC (In/Out)",
            f"{m_a['peak_bsfc']:.1f}x",
            f"{m_b['peak_bsfc']:.1f}x",
            _delta_pill(peak_bsfc_delta, f"{peak_bsfc_delta:+.1f}x", higher_is_better=False),
        ),
        (
            "Effective Yield (Out/In)",
            f"{m_a['yield_ratio']:.1%}",
            f"{m_b['yield_ratio']:.1%}",
            _delta_pill(yield_delta, f"{yield_delta:+.1f} pp", higher_is_better=True),
        ),
        (
            "Thermal Bloat Turns",
            str(m_a["bloat_turns"]),
            str(m_b["bloat_turns"]),
            _delta_pill(bloat_delta, f"{bloat_delta:+d}", higher_is_better=False),
        ),
        (
            "Total Wall Time",
            _fmt_wall_time(m_a["total_wall_ms"]),
            _fmt_wall_time(m_b["total_wall_ms"]),
            _delta_pill(
                wall_delta,
                f"{wall_delta:+,.1f} ms{_fmt_pct_delta(m_a['total_wall_ms'], m_b['total_wall_ms'])}",
                higher_is_better=False,
            ),
        ),
        (
            "Median Turn Latency",
            f"{m_a['median_latency_ms']:,.1f} ms",
            f"{m_b['median_latency_ms']:,.1f} ms",
            _delta_pill(
                med_lat_delta,
                f"{med_lat_delta:+,.1f} ms{_fmt_pct_delta(m_a['median_latency_ms'], m_b['median_latency_ms'])}",
                higher_is_better=False,
            ),
        ),
        (
            "P95 Turn Latency",
            f"{m_a['p95_latency_ms']:,.1f} ms",
            f"{m_b['p95_latency_ms']:,.1f} ms",
            _delta_pill(
                p95_lat_delta,
                f"{p95_lat_delta:+,.1f} ms{_fmt_pct_delta(m_a['p95_latency_ms'], m_b['p95_latency_ms'])}",
                higher_is_better=False,
            ),
        ),
        (
            "Total Latency (ms)",
            f"{m_a['total_latency_ms']:,.1f}",
            f"{m_b['total_latency_ms']:,.1f}",
            _delta_pill(lat_delta, f"{lat_delta:+,.1f} ms", higher_is_better=False),
        ),
        (
            "Final Cost (USD)",
            f"${m_a['final_cost']:.4f}",
            f"${m_b['final_cost']:.4f}",
            _delta_pill(
                cost_delta,
                f"${cost_delta:+.4f}{_fmt_pct_delta(m_a['final_cost'], m_b['final_cost'])}",
                higher_is_better=False,
            ),
        ),
    ]
    fuel_summary_tbody = "\n            ".join(
        f'<tr><td>{escape(metric)}</td><td class="num col-a">{escape(va)}</td>'
        f'<td class="num col-b">{escape(vb)}</td><td class="num">{dhtml}</td></tr>'
        for metric, va, vb, dhtml in fuel_summary_spec
    )

    # Drift / Autopsy outcome summary
    da = m_a["drift_turn"]
    db = m_b["drift_turn"]
    if da is None and db is None:
        autopsy_summary = "Neither run recorded terminal drift."
    elif da is not None and db is None:
        autopsy_summary = f"Run A drifted at Turn {da}; Run B remained intact."
    elif da is None and db is not None:
        autopsy_summary = f"Run A remained intact; Run B drifted at Turn {db}."
    else:
        diff_turns = int(db) - int(da)
        autopsy_summary = f"Run A drifted at Turn {da} vs. Run B drifted at Turn {db} ({diff_turns:+d} turns)."

    autopsy_a_html = _compare_autopsy_card("a", "A", label_a, sheet_a)
    autopsy_b_html = _compare_autopsy_card("b", "B", label_b, sheet_b)
    crc_a = compute_cache_reality_check(sheet_a, human_ttl_turns=cache_ttl_turns)
    crc_b = compute_cache_reality_check(sheet_b, human_ttl_turns=cache_ttl_turns)
    crc_a_html = _cache_reality_html(crc_a, heading=f"Cache Reality Check — A: {label_a}")
    crc_b_html = _cache_reality_html(crc_b, heading=f"Cache Reality Check — B: {label_b}")
    mode_badge_a = m_a["run_mode_badge"]
    mode_badge_b = m_b["run_mode_badge"]
    mode_cls_a = "mode-badge sim" if mode_badge_a == "SIMULATED" else "mode-badge live"
    mode_cls_b = "mode-badge sim" if mode_badge_b == "SIMULATED" else "mode-badge live"

    esc_label_a = escape(label_a)
    esc_label_b = escape(label_b)
    esc_sub_a = escape(m_a["hero_subtext"])
    esc_sub_b = escape(m_b["hero_subtext"])
    esc_badge_a = escape(m_a["verify_badge"])
    esc_badge_b = escape(m_b["verify_badge"])
    esc_seal_a = escape(m_a["integrity_badge"])
    esc_seal_b = escape(m_b["integrity_badge"])
    esc_ps_a = escape(m_a["ps_version"])
    esc_ps_b = escape(m_b["ps_version"])
    esc_run_meta_a = escape(f"{sheet_a.started_at} → {sheet_a.finished_at or 'in progress'}")
    esc_run_meta_b = escape(f"{sheet_b.started_at} → {sheet_b.finished_at or 'in progress'}")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Polydyno Head-to-Head Compare — {esc_label_a} vs {esc_label_b}</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #0d1117;
      --panel: #161b22;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #58a6ff;
      --good: #3fb950;
      --warn: #f0883e;
      --bad: #ff4d4f;
      --border: #30363d;
    }}
    * {{ box-sizing: border-box; }}
    {_CHART_OVERFLOW_SAFE_CSS}
    {_COMPARE_OVERFLOW_SAFE_CSS}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1240px; margin: 0 auto; padding: 24px 16px 48px; }}
    h1 {{ font-size: 1.4rem; margin: 0 0 6px; }}
    h2 {{ margin: 0 0 4px; font-size: 1rem; }}
    h3 {{ margin: 16px 0 8px; font-size: 0.9rem; color: var(--text); }}
    .sub {{ color: var(--muted); margin: 0 0 18px; font-size: 0.88rem; }}
    .a {{ color: var(--accent); }}
    .b {{ color: var(--good); }}
    .muted {{ color: var(--muted); }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 13px 14px;
    }}
    .kpi label {{
      display: block;
      font-size: 0.72rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 6px;
    }}
    .kpi.hero {{
      grid-column: 1 / -1;
      border-color: #388bfd;
      background: linear-gradient(135deg, #1c2333 0%, #161b22 100%);
      padding: 16px 18px;
    }}
    .hero-grid {{
      display: grid;
      grid-template-columns: 1fr auto 1fr;
      gap: 16px;
      align-items: center;
    }}
    @media (max-width: 780px) {{
      .hero-grid {{ grid-template-columns: 1fr; }}
    }}
    .hero-side {{
      background: rgba(13, 17, 23, 0.45);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
    }}
    .hero-side.side-a {{ border-left: 3px solid var(--accent); }}
    .hero-side.side-b {{ border-left: 3px solid var(--good); }}
    .hero-label {{ font-size: 0.85rem; font-weight: 700; margin-bottom: 2px; }}
    .polyscore-value {{
      display: block;
      font-size: 2.35rem;
      font-weight: 800;
      line-height: 1.1;
      margin: 2px 0 6px;
    }}
    .polyscore-denom {{ font-size: 1rem; font-weight: 500; color: var(--muted); }}
    .poly-sub {{ font-size: 0.82rem; color: var(--muted); }}
    .verify {{
      display: inline-block;
      margin-top: 6px;
      font-size: 0.76rem;
      color: var(--good);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    .hero-center {{ text-align: center; padding: 4px 8px; }}
    .hero-vs {{ font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 6px; }}
    .hash-warn {{
      margin-top: 12px;
      padding: 8px 12px;
      border-radius: 6px;
      background: rgba(240, 136, 62, 0.14);
      border: 1px solid rgba(240, 136, 62, 0.45);
      color: #f0883e;
      font-size: 0.82rem;
    }}
    .mode-warn {{
      margin-top: 12px;
      padding: 10px 14px;
      border-radius: 6px;
      background: rgba(255, 77, 79, 0.18);
      border: 1px solid rgba(255, 77, 79, 0.65);
      color: #ff7b72;
      font-size: 0.86rem;
      font-weight: 700;
    }}
    .mode-badge {{
      display: inline-block;
      margin-left: 6px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.68rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      vertical-align: middle;
    }}
    .mode-badge.sim {{
      background: rgba(240, 136, 62, 0.18);
      border: 1px solid rgba(240, 136, 62, 0.55);
      color: #f0883e;
    }}
    .mode-badge.live {{
      background: rgba(63, 185, 80, 0.18);
      border: 1px solid rgba(63, 185, 80, 0.55);
      color: #3fb950;
    }}
    .crc-meta {{ margin: 0 0 8px; font-size: 0.80rem; color: var(--muted); }}
    .crc-note {{ margin: 8px 0 0; font-size: 0.76rem; color: var(--muted); }}
    .crc-subpanel {{ min-width: 0; }}
    .crc-heading {{ margin: 0 0 4px; font-size: 0.92rem; line-height: 1.3; }}
    .crc-subtitle {{ margin: 0 0 8px; font-size: 0.72rem; color: var(--muted); line-height: 1.4; }}
    .crc-table-scroll {{ overflow-x: auto; max-width: 100%; -webkit-overflow-scrolling: touch; }}
    .crc-table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
    .crc-table th, .crc-table td {{ padding: 6px 8px; border-bottom: 1px solid #21262d; text-align: left; }}
    .crc-table th {{ color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .crc-table .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .crc-table .crc-warn td {{ background: rgba(240, 136, 62, 0.08); }}
    .crc-table-compact th, .crc-table-compact td {{ padding: 3px 5px; font-size: 0.7rem; }}
    .crc-table-compact th {{ white-space: nowrap; }}
    .crc-recorded td {{ background: rgba(88, 166, 255, 0.06); }}
    .crc-muted {{ color: var(--muted); }}
    .crc-good {{ color: var(--good); }}
    .crc-accent {{ color: var(--accent); }}
    .ab-row {{
      display: flex;
      align-items: baseline;
      gap: 8px;
      margin: 2px 0;
      font-size: 0.88rem;
    }}
    .tag-a, .tag-b {{
      display: inline-block;
      min-width: 18px;
      text-align: center;
      font-size: 0.68rem;
      font-weight: 700;
      padding: 1px 5px;
      border-radius: 4px;
      flex-shrink: 0;
    }}
    .tag-a {{ background: rgba(88, 166, 255, 0.16); color: var(--accent); }}
    .tag-b {{ background: rgba(63, 185, 80, 0.16); color: var(--good); }}
    .ab-val {{ font-weight: 600; overflow-wrap: anywhere; word-break: break-word; }}
    .kpi-delta {{ margin-top: 6px; }}
    .delta {{
      display: inline-block;
      font-size: 0.74rem;
      font-weight: 600;
      padding: 2px 7px;
      border-radius: 999px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    .delta-pos {{ background: rgba(63, 185, 80, 0.16); color: #3fb950; border: 1px solid rgba(63, 185, 80, 0.35); }}
    .delta-neg {{ background: rgba(255, 77, 79, 0.16); color: #ff7b72; border: 1px solid rgba(255, 77, 79, 0.35); }}
    .delta-neutral {{ background: rgba(139, 148, 158, 0.14); color: var(--muted); border: 1px solid rgba(139, 148, 158, 0.3); }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 20px;
    }}
    .panel-sub {{ margin: 0 0 12px; font-size: 0.82rem; color: var(--muted); }}
    canvas {{ max-height: 400px; }}
    .table-wrap {{
      margin-top: 14px;
      overflow-x: auto;
      max-height: 360px;
      overflow-y: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #0d1117;
    }}
    .table-wrap.compact {{ max-height: none; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.8rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    th, td {{
      padding: 7px 10px;
      border-bottom: 1px solid #21262d;
      white-space: nowrap;
      text-align: left;
    }}
    th {{
      position: sticky;
      top: 0;
      background: #161b22;
      color: var(--muted);
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      z-index: 1;
    }}
    td.num, th.num {{ text-align: right; }}
    td.col-a {{ color: #a5d6ff; }}
    td.col-b {{ color: #7ee787; }}
    td.empty-cell {{ text-align: center; color: var(--muted); padding: 14px; }}
    details {{ margin-top: 14px; }}
    summary {{
      cursor: pointer;
      font-size: 0.86rem;
      font-weight: 600;
      color: var(--accent);
      user-select: none;
    }}
    .pill {{
      display: inline-block;
      padding: 1px 7px;
      border-radius: 999px;
      font-size: 0.7rem;
      font-weight: 600;
    }}
    .pill-good {{ background: rgba(63, 185, 80, 0.16); color: #3fb950; }}
    .pill-warn {{ background: rgba(240, 136, 62, 0.18); color: #f0883e; }}
    .pill-bad {{ background: rgba(255, 77, 79, 0.18); color: #ff7b72; }}
    .pill-muted {{ background: rgba(139, 148, 158, 0.14); color: var(--muted); }}
    .autopsy-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
      margin-top: 12px;
    }}
    .autopsy-grid > .run-stack {{
      min-width: 0;
    }}
    @media (max-width: 860px) {{
      .autopsy-grid {{ grid-template-columns: 1fr; }}
    }}
    .autopsy-card {{
      background: #0d1117;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
    }}
    .autopsy-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 10px;
      font-size: 0.88rem;
    }}
    .autopsy-clean {{
      color: var(--good);
      font-size: 0.84rem;
      padding: 10px 12px;
      border-radius: 6px;
      background: rgba(63, 185, 80, 0.08);
      border: 1px solid rgba(63, 185, 80, 0.25);
    }}
    .autopsy-noise {{
      white-space: pre-wrap;
      font-size: 0.82rem;
      color: var(--muted);
      border-left: 3px solid #d29922;
      padding-left: 10px;
      margin-bottom: 12px;
    }}
    .diff-wrap {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.76rem;
      overflow-x: auto;
      border-radius: 8px;
      border: 1px solid var(--border);
      padding: 8px;
      background: #010409;
    }}
    .diff-add {{ color: #3fb950; }}
    .diff-del {{ color: #ff7b72; }}
    .diff-hunk {{ color: var(--accent); }}
    .diff-meta {{ color: var(--muted); }}
    .diff-ctx {{ color: var(--text); }}
    .run-stack {{
      margin-bottom: 26px;
      padding-bottom: 22px;
      border-bottom: 1px solid var(--border);
    }}
    .run-stack-title {{
      margin: 0 0 8px;
      font-size: 0.95rem;
      font-weight: 700;
    }}
    .cta {{
      margin-top: 28px;
      padding: 16px 18px;
      border-radius: 10px;
      border: 1px solid #238636;
      background: linear-gradient(90deg, #122117, #161b22);
      font-size: 0.95rem;
    }}
    .cta a {{ color: #58a6ff; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>🏎️ Polydyno Head-to-Head Comparison</h1>
    <p class="sub">
      <strong class="a">A ({esc_label_a})</strong>: {esc_run_meta_a} &nbsp;·&nbsp;
      <strong class="b">B ({esc_label_b})</strong>: {esc_run_meta_b}
    </p>
    <div class="kpis">
      <div class="kpi hero">
        <label>{esc_ps_a} vs {esc_ps_b} — Head-to-Head</label>
        <div class="hero-grid">
          <div class="hero-side side-a">
            <div class="hero-label a">A: {esc_label_a} <span class="{mode_cls_a}">{escape(mode_badge_a)}</span></div>
            <span class="polyscore-value a">{m_a['score']} <span class="polyscore-denom">/ 1000</span></span>
            <div class="poly-sub">{esc_sub_a}</div>
            <span class="verify">{esc_badge_a}</span>
            <span class="verify">{esc_seal_a}</span>
          </div>
          <div class="hero-center">
            <div class="hero-vs">B vs A Delta</div>
            {hero_delta_html}
            {hero_resource_html}
          </div>
          <div class="hero-side side-b">
            <div class="hero-label b">B: {esc_label_b} <span class="{mode_cls_b}">{escape(mode_badge_b)}</span></div>
            <span class="polyscore-value b">{m_b['score']} <span class="polyscore-denom">/ 1000</span></span>
            <div class="poly-sub">{esc_sub_b}</div>
            <span class="verify">{esc_badge_b}</span>
            <span class="verify">{esc_seal_b}</span>
          </div>
        </div>
        {mode_warn_html}
        {hash_warn_html}
      </div>
      {kpis_html}
    </div>

    <div class="panel">
      <h2>⚡ Power Band vs. Parasitic Output Churn (Dyno Crossover)</h2>
      <p class="panel-sub">Full-width per-run charts and crossover tables stacked vertically (Run A, then Run B).</p>

      <div class="run-stack">
        <h3 class="run-stack-title a">Run A — {esc_label_a}</h3>
        <p class="panel-sub">Left Y: Structural Torque (0–1000) &amp; Retention (%) · Right Y: Collateral Churn (chars) &amp; Net Diff (lines)</p>
        <canvas id="cmpPowerPlotA"></canvas>
        <h3>Dyno Crossover Breakdown ({turns_a_count} turns)</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="num">Turn</th>
                <th class="num">Torque</th>
                <th class="num">Ret%</th>
                <th class="num">Net Diff</th>
                <th class="num">Churn</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {crossover_a_tbody}
            </tbody>
          </table>
        </div>
      </div>

      <div class="run-stack">
        <h3 class="run-stack-title b">Run B — {esc_label_b}</h3>
        <p class="panel-sub">Left Y: Structural Torque (0–1000) &amp; Retention (%) · Right Y: Collateral Churn (chars) &amp; Net Diff (lines)</p>
        <canvas id="cmpPowerPlotB"></canvas>
        <h3>Dyno Crossover Breakdown ({turns_b_count} turns)</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="num">Turn</th>
                <th class="num">Torque</th>
                <th class="num">Ret%</th>
                <th class="num">Net Diff</th>
                <th class="num">Churn</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {crossover_b_tbody}
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="panel">
      <h2>🔥 Fuel Burn &amp; Context Telemetry (Tokens &amp; Cost)</h2>
      <h3>Head-to-Head Aggregate Fuel &amp; Cost Summary</h3>
      <div class="table-wrap compact">
        <table>
          <thead>
            <tr>
              <th>Metric</th>
              <th class="num">A: {esc_label_a}</th>
              <th class="num">B: {esc_label_b}</th>
              <th class="num">Δ (B − A)</th>
            </tr>
          </thead>
          <tbody>
            {fuel_summary_tbody}
          </tbody>
        </table>
      </div>

      <div class="run-stack">
        <h3 class="run-stack-title a">Run A — {esc_label_a}</h3>
        <p class="panel-sub">Left Y: Input Tokens &amp; Self-Repair Recovery Tokens · Right Y: Cumulative API Cost (USD)</p>
        <canvas id="cmpTokenPlotA"></canvas>
        <h3>Run A Fuel &amp; Cost Summary</h3>
        <div class="table-wrap compact">
          <table>
            <thead><tr><th>Metric</th><th class="num">Value</th></tr></thead>
            <tbody>{fuel_run_summary_a_tbody}</tbody>
          </table>
        </div>
        <details open>
          <summary>Run A Turn-by-Turn Token &amp; Cost Breakdown ({turns_a_count} turns)</summary>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th class="num">Turn</th>
                  <th class="num">Input</th>
                  <th class="num">Output</th>
                  <th class="num">Cached</th>
                  <th class="num">Recovery</th>
                  <th class="num">Cost</th>
                  <th class="num">BSFC</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>{fuel_turn_a_tbody}</tbody>
            </table>
          </div>
        </details>
      </div>

      <div class="run-stack">
        <h3 class="run-stack-title b">Run B — {esc_label_b}</h3>
        <p class="panel-sub">Left Y: Input Tokens &amp; Self-Repair Recovery Tokens · Right Y: Cumulative API Cost (USD)</p>
        <canvas id="cmpTokenPlotB"></canvas>
        <h3>Run B Fuel &amp; Cost Summary</h3>
        <div class="table-wrap compact">
          <table>
            <thead><tr><th>Metric</th><th class="num">Value</th></tr></thead>
            <tbody>{fuel_run_summary_b_tbody}</tbody>
          </table>
        </div>
        <details open>
          <summary>Run B Turn-by-Turn Token &amp; Cost Breakdown ({turns_b_count} turns)</summary>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th class="num">Turn</th>
                  <th class="num">Input</th>
                  <th class="num">Output</th>
                  <th class="num">Cached</th>
                  <th class="num">Recovery</th>
                  <th class="num">Cost</th>
                  <th class="num">BSFC</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>{fuel_turn_b_tbody}</tbody>
            </table>
          </div>
        </details>
      </div>
    </div>

    <div class="panel">
      <h2>💸 Cache Reality Check (A vs B)</h2>
      <div class="autopsy-grid crc-compare-grid">
        <div class="run-stack crc-grid-card">{crc_a_html}</div>
        <div class="run-stack crc-grid-card">{crc_b_html}</div>
      </div>
    </div>

    <div class="panel">
      <h2>Black Box Autopsy (A vs B)</h2>
      <p class="panel-sub">{escape(autopsy_summary)}</p>
      <div class="autopsy-grid">
        {autopsy_a_html}
        {autopsy_b_html}
      </div>
    </div>

    <div class="cta">
      🏎️ Stop Context Detonation. Eliminate multi-turn drift and cut token overhead with the Polycracker ECU →
      <a href="https://polycracker.dev" target="_blank" rel="noopener">polycracker.dev</a>
    </div>
  </div>
  <script>
    const labelsA = {js_labels_a};
    const labelsB = {js_labels_b};
    const labelA = {js_label_a};
    const labelB = {js_label_b};
    const torqueA = {js_torque_a};
    const torqueB = {js_torque_b};
    const retentionA = {js_ret_a};
    const retentionB = {js_ret_b};
    const churnA = {js_churn_a};
    const churnB = {js_churn_b};
    const netDiffA = {js_net_diff_a};
    const netDiffB = {js_net_diff_b};
    const linesAddedA = {js_lines_added_a};
    const linesAddedB = {js_lines_added_b};
    const linesRemovedA = {js_lines_removed_a};
    const linesRemovedB = {js_lines_removed_b};
    const repairA = {js_repair_a};
    const repairB = {js_repair_b};
    const cascadingA = {js_cascading_a};
    const cascadingB = {js_cascading_b};
    const inA = {js_in_a};
    const inB = {js_in_b};
    const recoveryA = {js_rec_a};
    const recoveryB = {js_rec_b};
    const costA = {js_cost_a};
    const costB = {js_cost_b};
    const driftTurnA = {js_drift_a};
    const driftTurnB = {js_drift_b};

    const makeDriftCliffPlugin = (pluginId, labels, driftTurn, repairAttempts, cascadingBreaks) => {{
      const lastTurnIdx = Math.max(labels.length - 1, 0);
      const nearRightEdge = (idx) => lastTurnIdx > 0 && idx >= Math.ceil(lastTurnIdx * 0.85);
      const drawVLineLabel = (ctx2, text, x, y, idx, {{ font = '11px sans-serif', color = '#e6edf3' }} = {{}}) => {{
        const flip = nearRightEdge(idx);
        ctx2.font = font;
        ctx2.fillStyle = color;
        ctx2.textAlign = flip ? 'right' : 'left';
        ctx2.textBaseline = 'alphabetic';
        ctx2.fillText(text, flip ? x - 6 : x + 6, y);
        ctx2.textAlign = 'left';
      }};
      return {{
        id: pluginId,
        afterDraw(chart) {{
          if (!labels.length) return;
          const {{ top, bottom }} = chart.chartArea;
          const ctx2 = chart.ctx;
          ctx2.save();
          labels.forEach((lbl, idx) => {{
            if (repairAttempts[idx] > 0) {{
              const rx = chart.scales.x.getPixelForValue(lbl);
              ctx2.strokeStyle = cascadingBreaks[idx] > 0 ? 'rgba(255,77,79,0.55)' : 'rgba(240,136,62,0.55)';
              ctx2.lineWidth = 2;
              ctx2.setLineDash([4, 4]);
              ctx2.beginPath();
              ctx2.moveTo(rx, top);
              ctx2.lineTo(rx, bottom);
              ctx2.stroke();
              ctx2.setLineDash([]);
              const tag = cascadingBreaks[idx] > 0
                ? `T${{lbl}}: ${{repairAttempts[idx]}}R / ${{cascadingBreaks[idx]}}C`
                : `T${{lbl}}: ${{repairAttempts[idx]}}R clean`;
              const tagColor = cascadingBreaks[idx] > 0 ? '#ff7b72' : '#f0883e';
              drawVLineLabel(ctx2, tag, rx, top + 28, idx, {{ font: '11px sans-serif', color: tagColor }});
            }}
          }});
          if (driftTurn !== null) {{
            const idx = labels.indexOf(String(driftTurn));
            if (idx >= 0) {{
              const x = chart.scales.x.getPixelForValue(labels[idx]);
              ctx2.strokeStyle = '#ff4d4f';
              ctx2.lineWidth = 3;
              ctx2.beginPath();
              ctx2.moveTo(x, top);
              ctx2.lineTo(x, bottom);
              ctx2.stroke();
              drawVLineLabel(
                ctx2,
                'Drift Cliff T' + driftTurn,
                x,
                top + 14,
                idx,
                {{ font: '12px sans-serif', color: '#ff4d4f' }},
              );
            }}
          }}
          ctx2.restore();
        }},
      }};
    }};

    const initRunPowerChart = (canvasId, labels, runLabel, torqueSeries, retentionPct, collateralChurn, netDiffLines, linesAdded, linesRemoved, repairAttempts, cascadingBreaks, driftTurn, accent) => {{
      const powerPointColors = labels.map((lbl, idx) => {{
        if (driftTurn !== null && String(lbl) === String(driftTurn)) return '#ff4d4f';
        if (cascadingBreaks[idx] > 0) return '#ff4d4f';
        if (repairAttempts[idx] > 0) return '#f0883e';
        return accent;
      }});
      const pointRadii = labels.map((_, idx) => (repairAttempts[idx] > 0 || cascadingBreaks[idx] > 0 ? 7 : 3));
      const pluginId = canvasId + 'Drift';
      new Chart(document.getElementById(canvasId), {{
        plugins: [makeDriftCliffPlugin(pluginId, labels, driftTurn, repairAttempts, cascadingBreaks)],
        type: 'line',
        data: {{
          labels,
          datasets: [
            {{
              label: runLabel + ' · Structural Torque',
              data: torqueSeries,
              borderColor: accent,
              backgroundColor: accent === '#58a6ff' ? 'rgba(88,166,255,0.14)' : 'rgba(63,185,80,0.14)',
              fill: true,
              pointBackgroundColor: powerPointColors,
              pointBorderColor: powerPointColors,
              pointRadius: pointRadii,
              borderWidth: 2.5,
              yAxisID: 'yPower',
              tension: 0.2,
              order: 1,
            }},
            {{
              label: runLabel + ' · Retention %',
              data: retentionPct,
              borderColor: accent === '#58a6ff' ? '#79c0ff' : '#56d364',
              borderDash: [5, 4],
              pointRadius: 2,
              borderWidth: 1.8,
              yAxisID: 'yPower',
              spanGaps: true,
              tension: 0.2,
              order: 2,
            }},
            {{
              type: 'bar',
              label: runLabel + ' · Collateral Churn (chars)',
              data: collateralChurn,
              borderColor: '#ff4d4f',
              backgroundColor: 'rgba(255,77,79,0.55)',
              borderWidth: 1,
              yAxisID: 'yChurn',
              order: 3,
            }},
            {{
              label: runLabel + ' · Net Diff (lines)',
              data: netDiffLines,
              borderColor: '#f0883e',
              pointRadius: 3,
              borderWidth: 2,
              yAxisID: 'yChurn',
              tension: 0.2,
              order: 2,
            }},
          ],
        }},
        options: {{
          responsive: true,
          interaction: {{ mode: 'index', intersect: false }},
          plugins: {{
            legend: {{ labels: {{ color: '#e6edf3' }} }},
            tooltip: {{
              callbacks: {{
                afterBody(items) {{
                  if (!items || !items.length) return '';
                  const idx = items[0].dataIndex;
                  return `Line Diff: +${{linesAdded[idx]}} / -${{linesRemoved[idx]}} lines (${{repairAttempts[idx] || 0}}R/${{cascadingBreaks[idx] || 0}}C)`;
                }},
              }},
            }},
          }},
          scales: {{
            x: {{
              ticks: {{ color: '#8b949e' }},
              grid: {{ color: '#30363d' }},
              title: {{ display: true, text: 'Turn (RPM Sweep)', color: '#8b949e' }},
            }},
            yPower: {{
              type: 'linear',
              position: 'left',
              min: 0,
              suggestedMax: 400,
              ticks: {{ color: accent }},
              grid: {{ color: '#30363d' }},
              title: {{ display: true, text: 'Structural Torque (0–1000) / Retention (%)', color: accent }},
            }},
            yChurn: {{
              type: 'linear',
              position: 'right',
              min: 0,
              ticks: {{ color: '#ff7b72' }},
              grid: {{ drawOnChartArea: false }},
              title: {{ display: true, text: 'Parasitic Loss: Collateral Churn & Net Diff', color: '#ff7b72' }},
            }},
          }},
        }},
      }});
    }};

    const initRunTokenChart = (canvasId, labels, runLabel, inputTokens, recoveryTokens, repairAttempts, cascadingBreaks, costs, driftTurn, accent) => {{
      const tokenPointColors = labels.map((_, idx) => {{
        if (cascadingBreaks[idx] > 0) return '#ff4d4f';
        if (repairAttempts[idx] > 0) return '#f0883e';
        return accent;
      }});
      const pointRadii = labels.map((_, idx) => (repairAttempts[idx] > 0 || cascadingBreaks[idx] > 0 ? 7 : 3));
      const pluginId = canvasId + 'Drift';
      new Chart(document.getElementById(canvasId), {{
        plugins: [makeDriftCliffPlugin(pluginId, labels, driftTurn, repairAttempts, cascadingBreaks)],
        type: 'line',
        data: {{
          labels,
          datasets: [
            {{
              label: runLabel + ' · Input Tokens',
              data: inputTokens,
              borderColor: accent,
              backgroundColor: accent === '#58a6ff' ? 'rgba(88,166,255,0.15)' : 'rgba(63,185,80,0.15)',
              pointBackgroundColor: tokenPointColors,
              pointBorderColor: tokenPointColors,
              pointRadius: pointRadii,
              yAxisID: 'yTokens',
              tension: 0.2,
            }},
            {{
              type: 'bar',
              label: runLabel + ' · Recovery Tokens',
              data: recoveryTokens,
              borderColor: '#f0883e',
              backgroundColor: 'rgba(240,136,62,0.45)',
              yAxisID: 'yTokens',
            }},
            {{
              label: runLabel + ' · Cumulative Cost ($)',
              data: costs,
              borderColor: '#d2a8ff',
              backgroundColor: 'rgba(210,168,255,0.12)',
              yAxisID: 'yCost',
              tension: 0.2,
            }},
          ],
        }},
        options: {{
          responsive: true,
          interaction: {{ mode: 'index', intersect: false }},
          plugins: {{
            legend: {{ labels: {{ color: '#e6edf3' }} }},
          }},
          scales: {{
            x: {{
              ticks: {{ color: '#8b949e' }},
              grid: {{ color: '#30363d' }},
              title: {{ display: true, text: 'Turn (RPM Sweep)', color: '#8b949e' }},
            }},
            yTokens: {{
              type: 'linear',
              position: 'left',
              min: 0,
              ticks: {{ color: accent }},
              grid: {{ color: '#30363d' }},
              title: {{ display: true, text: 'Input & Recovery Tokens', color: accent }},
            }},
            yCost: {{
              type: 'linear',
              position: 'right',
              min: 0,
              ticks: {{ color: '#d2a8ff' }},
              grid: {{ drawOnChartArea: false }},
              title: {{ display: true, text: 'Cumulative Cost ($)', color: '#d2a8ff' }},
            }},
          }},
        }},
      }});
    }};

    initRunPowerChart('cmpPowerPlotA', labelsA, labelA, torqueA, retentionA, churnA, netDiffA, linesAddedA, linesRemovedA, repairA, cascadingA, driftTurnA, '#58a6ff');
    initRunPowerChart('cmpPowerPlotB', labelsB, labelB, torqueB, retentionB, churnB, netDiffB, linesAddedB, linesRemovedB, repairB, cascadingB, driftTurnB, '#3fb950');
    initRunTokenChart('cmpTokenPlotA', labelsA, labelA, inA, recoveryA, repairA, cascadingA, costA, driftTurnA, '#58a6ff');
    initRunTokenChart('cmpTokenPlotB', labelsB, labelB, inB, recoveryB, repairB, cascadingB, costB, driftTurnB, '#3fb950');
  </script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def export_html_compare_chart_from_paths(
    sheet_a_path: str | Path,
    sheet_b_path: str | Path,
    results_dir: str | Path = "results",
    *,
    cache_ttl_turns: int | None = None,
) -> Path:
    return export_html_compare_chart(
        load_dyno_sheet(sheet_a_path),
        load_dyno_sheet(sheet_b_path),
        results_dir=results_dir,
        cache_ttl_turns=cache_ttl_turns,
    )
