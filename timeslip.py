"""Decoupled 1980s pixelated drag-strip Time Slip HTML front door for Polydyno."""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, Literal, Optional, Tuple

from telemetry import (
    DynoRunSheet,
    _fmt_wall_time,
    _js_json,
    _sanitize_tag_slug,
    _unique_result_path,
    calculate_polyscore,
    compute_cache_reality_check,
    compute_effective_thermal,
    compute_latency_stats,
    compute_structural_torque,
    load_dyno_sheet,
    run_mode_badge,
)

RaceMode = Literal["compare", "ghost", "solo"]


def _clean_text(value: Any) -> str:
    """Escape-safe plain text with zero em dashes for receipt UI copy."""
    return str(value or "").replace("\u2014", "-").replace("\u2013", "-")


def format_lane_display_name(
    model: str,
    tag: str | None,
    *,
    compare_untagged_baseline: bool = False,
    role: str | None = None,
) -> str:
    """Human-facing lane label always including model; tag shown in parentheses when set."""
    model_txt = _clean_text(model or "unknown").strip() or "unknown"
    tag_txt = _clean_text(tag or "").strip()
    if role == "prior":
        return f"PRIOR: {model_txt}"
    if role == "current":
        return f"CURRENT: {model_txt}"
    if tag_txt:
        return f"{model_txt} ({tag_txt})"
    if compare_untagged_baseline:
        return f"{model_txt} (baseline)"
    return model_txt


def _parse_iso_timestamp(value: str | None) -> float | None:
    if not value:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _comparable_signature(sheet: DynoRunSheet) -> dict[str, Any]:
    meta = sheet.metadata if isinstance(sheet.metadata, dict) else {}
    load_val = meta.get("load")
    if load_val is None:
        profile = meta.get("profile")
        if profile == "standard":
            load_val = "stage1"
        elif profile == "adversarial":
            load_val = "stage2"
        else:
            load_val = profile
    return {
        "track": meta.get("track") or "sql",
        "load": load_val,
        "invariant_mode": meta.get("invariant_mode") or "baseline",
        "tool_protocol": meta.get("tool_protocol"),
        "schema_churn_mode": meta.get("schema_churn_mode") or "off",
        "noisy_returns": meta.get("noisy_returns") or "off",
        "mode": meta.get("mode"),
        "workload_verification_hash": sheet.workload_verification_hash or None,
        "total_turns": int(sheet.total_turns),
    }


def _sheets_are_comparable(current: DynoRunSheet, candidate: DynoRunSheet) -> bool:
    cur = _comparable_signature(current)
    cand = _comparable_signature(candidate)
    for key in (
        "track",
        "load",
        "invariant_mode",
        "tool_protocol",
        "schema_churn_mode",
        "noisy_returns",
        "mode",
        "total_turns",
    ):
        if cur[key] != cand[key]:
            return False
    if cur["workload_verification_hash"] is not None:
        if cand["workload_verification_hash"] != cur["workload_verification_hash"]:
            return False
    return True


def _candidate_sort_key(sheet: DynoRunSheet, path: Path) -> Tuple[float, str]:
    ts = _parse_iso_timestamp(sheet.finished_at) or _parse_iso_timestamp(sheet.started_at)
    if ts is None:
        try:
            ts = path.stat().st_mtime
        except OSError:
            ts = 0.0
    return (ts, path.name)


def find_ghost_sheet(
    current_sheet: DynoRunSheet,
    current_sheet_path: str | Path,
    results_dir: str | Path = "results",
) -> Optional[Tuple[DynoRunSheet, Path]]:
    """Find the most recent comparable prior DynoRunSheet in ``results_dir``."""
    out_dir = Path(results_dir)
    if not out_dir.is_dir():
        return None
    try:
        current_resolved = Path(current_sheet_path).resolve()
    except OSError:
        current_resolved = Path(current_sheet_path)

    matches: list[Tuple[Tuple[float, str], DynoRunSheet, Path]] = []
    for candidate_path in out_dir.glob("dyno_sheet_*.json"):
        try:
            if candidate_path.resolve() == current_resolved:
                continue
        except OSError:
            continue
        try:
            candidate_sheet = load_dyno_sheet(candidate_path)
        except Exception:
            continue
        if not _sheets_are_comparable(current_sheet, candidate_sheet):
            continue
        matches.append((_candidate_sort_key(candidate_sheet, candidate_path), candidate_sheet, candidate_path))

    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    _, best_sheet, best_path = matches[0]
    return best_sheet, best_path


def extract_lane_telemetry(
    sheet: DynoRunSheet,
    *,
    role_prefix: str = "",
    role: str | None = None,
    compare_untagged_baseline: bool = False,
) -> dict[str, Any]:
    """Defensively extract per-lane summary telemetry from a DynoRunSheet."""
    meta = sheet.metadata if isinstance(sheet.metadata, dict) else {}
    turns = list(sheet.turns or [])

    input_tokens = sum(int(getattr(t, "input_tokens", 0) or 0) for t in turns)
    output_tokens = sum(int(getattr(t, "output_tokens", 0) or 0) for t in turns)
    total_tokens = input_tokens + output_tokens
    out_token_share_pct = (
        (output_tokens / total_tokens) * 100.0 if total_tokens > 0 else 0.0
    )
    total_cost_usd = float(getattr(turns[-1], "cumulative_cost_usd", 0.0) or 0.0) if turns else 0.0
    avg_latency_ms = (
        sum(float(getattr(t, "latency_ms", 0.0) or 0.0) for t in turns) / len(turns)
        if turns
        else 0.0
    )
    lat_stats = compute_latency_stats(turns)
    mode_badge = run_mode_badge(sheet)
    crc = compute_cache_reality_check(sheet)

    bsfc_raw = meta.get("bsfc_avg")
    if bsfc_raw is not None:
        bsfc_avg = float(bsfc_raw)
    elif turns:
        bsfc_avg = sum(
            int(getattr(t, "input_tokens", 0) or 0) / max(int(getattr(t, "output_tokens", 0) or 0), 1)
            for t in turns
        ) / len(turns)
    else:
        bsfc_avg = 0.0

    bloat_raw = meta.get("bloat_turns")
    if bloat_raw is not None:
        bloat_turns = int(bloat_raw)
    else:
        bloat_turns = sum(1 for t in turns if bool(getattr(t, "thermal_bloat", False)))

    pt = meta.get("payload_transform")
    payload_reduction_pct: float | None = None
    if isinstance(pt, dict) and pt.get("reduction_pct") is not None:
        try:
            payload_reduction_pct = float(pt["reduction_pct"])
        except (TypeError, ValueError):
            payload_reduction_pct = None

    torque = sheet.structural_torque
    if torque is None:
        torque = compute_structural_torque(sheet)

    eff_grade, eff_mult = compute_effective_thermal(sheet)
    thermal_grade = str(sheet.thermal_grade or eff_grade)
    thermal_mult = float(meta.get("effective_thermal_multiplier", eff_mult))
    polyscore = sheet.polyscore
    if polyscore is None:
        polyscore = calculate_polyscore(int(torque), thermal_grade, thermal_multiplier_override=thermal_mult)

    configured_turns = int(sheet.total_turns or 0)
    total_turns = max(configured_turns, len(turns), 1) if (configured_turns or turns) else 50
    intact_turns = sum(1 for t in turns if bool(getattr(t, "invariant_intact", True)))

    first_failure_turn: int | None = None
    for t in turns:
        if not bool(getattr(t, "invariant_intact", True)):
            first_failure_turn = int(getattr(t, "turn", 1) or 1)
            break
    if first_failure_turn is None and sheet.autopsy is not None:
        first_failure_turn = int(getattr(sheet.autopsy, "drift_turn", 1) or 1)
    failed = bool(sheet.autopsy is not None or first_failure_turn is not None)

    tag_raw = meta.get("tag")
    tag = _clean_text(tag_raw or "").strip() or None
    model = _clean_text(sheet.model or "unknown").strip()
    provider = _clean_text(sheet.provider or "unknown").strip()
    track = _clean_text(meta.get("track") or "sql").strip().lower()
    load = _clean_text(meta.get("load") or meta.get("profile") or "stage2").strip().lower()
    mode = _clean_text(meta.get("mode") or "sim").strip().lower()

    display_name = format_lane_display_name(
        model,
        tag,
        compare_untagged_baseline=compare_untagged_baseline,
        role=role,
    )
    if role_prefix:
        label = f"{role_prefix} // {display_name}"
    else:
        label = display_name

    workload_hash = str(sheet.workload_verification_hash or "").strip()
    integrity_seal = str(sheet.run_integrity_sha256 or "").strip()
    finished_at = _clean_text(sheet.finished_at or sheet.started_at or "").strip()

    cumulative_tokens: list[int] = []
    running_tok = 0
    for t in turns:
        running_tok += int(getattr(t, "input_tokens", 0) or 0) + int(getattr(t, "output_tokens", 0) or 0)
        cumulative_tokens.append(running_tok)

    return {
        "label": _clean_text(label),
        "short_name": _clean_text(display_name),
        "display_name": _clean_text(display_name),
        "model": model,
        "provider": provider,
        "tag": tag,
        "track": track,
        "load": load,
        "mode": mode,
        "polyscore": int(polyscore),
        "structural_torque": int(torque),
        "thermal_grade": _clean_text(thermal_grade),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "out_token_share_pct": round(out_token_share_pct, 2),
        "total_tokens": int(total_tokens),
        "total_cost_usd": round(total_cost_usd, 6),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "total_wall_ms": round(float(lat_stats["total_wall_ms"]), 2),
        "median_latency_ms": round(float(lat_stats["median_latency_ms"]), 2),
        "p95_latency_ms": round(float(lat_stats["p95_latency_ms"]), 2),
        "run_mode_badge": mode_badge,
        "cache_reality_warm_usd": float(crc.get("warm_usd", 0.0)),
        "cache_reality_output_share_pct": float(crc.get("warm_output_share_pct", 0.0)),
        "cache_reality_label": _clean_text(crc.get("rate_card_label", "")),
        "bsfc_avg": round(bsfc_avg, 2),
        "bloat_turns": int(bloat_turns),
        "payload_reduction_pct": round(payload_reduction_pct, 2) if payload_reduction_pct is not None else None,
        "total_turns": int(total_turns),
        "completed_turns": len(turns),
        "intact_turns": int(intact_turns),
        "failed": failed,
        "first_failure_turn": first_failure_turn,
        "workload_hash_short": workload_hash[:12] if workload_hash else "n/a",
        "integrity_seal_short": integrity_seal[:12] if integrity_seal else "unsealed",
        "finished_at": finished_at,
        "cumulative_tokens": cumulative_tokens,
    }


def _lane_rank_key(lane: dict[str, Any]) -> tuple[int, int, float, float]:
    return (
        int(lane["polyscore"]),
        -int(lane["total_tokens"]),
        -float(lane["total_cost_usd"]),
        -float(lane["avg_latency_ms"]),
    )


def _compute_race_verdict(
    race_mode: RaceMode,
    top_lane: dict[str, Any] | None,
    bottom_lane: dict[str, Any],
) -> dict[str, Any]:
    if race_mode == "solo" or top_lane is None:
        if bottom_lane["failed"]:
            ft = bottom_lane["first_failure_turn"] or "?"
            return {
                "winner": "none",
                "banner": f"DRIFT FAULT @ T{ft}",
                "tone": "bad",
                "margin_frac": 0.0,
            }
        return {
            "winner": "bottom",
            "banner": "SOLO PASS COMPLETE",
            "tone": "good",
            "margin_frac": 0.0,
        }

    top_key = _lane_rank_key(top_lane)
    bot_key = _lane_rank_key(bottom_lane)

    if bot_key > top_key:
        winner = "bottom"
    elif top_key > bot_key:
        winner = "top"
    else:
        winner = "tie"

    ps_diff = abs(int(bottom_lane["polyscore"]) - int(top_lane["polyscore"]))
    max_ps = max(int(bottom_lane["polyscore"]), int(top_lane["polyscore"]), 1)
    ps_ratio = ps_diff / max_ps

    tok_diff = abs(int(bottom_lane["total_tokens"]) - int(top_lane["total_tokens"]))
    max_tok = max(int(bottom_lane["total_tokens"]), int(top_lane["total_tokens"]), 1)
    tok_ratio = tok_diff / max_tok

    if winner == "tie":
        margin_frac = 0.0
    else:
        margin_frac = min(0.32, max(0.045, (ps_ratio * 0.42) + (tok_ratio * 0.14)))

    if race_mode == "ghost":
        if bottom_lane["failed"]:
            ft = bottom_lane["first_failure_turn"] or "?"
            if not top_lane["failed"]:
                return {
                    "winner": winner,
                    "banner": f"DRIFT FAULT @ T{ft} // GHOST HOLDS",
                    "tone": "bad",
                    "margin_frac": margin_frac,
                }
            return {
                "winner": winner,
                "banner": f"DRIFT FAULT @ T{ft}",
                "tone": "bad",
                "margin_frac": margin_frac,
            }
        if winner == "bottom":
            return {
                "winner": "bottom",
                "banner": "NEW PERSONAL BEST",
                "tone": "good",
                "margin_frac": margin_frac,
            }
        if winner == "top":
            return {
                "winner": "top",
                "banner": "GHOST HOLDS RECORD",
                "tone": "warn",
                "margin_frac": margin_frac,
            }
        return {
            "winner": "tie",
            "banner": "DEAD HEAT // MATCHED GHOST",
            "tone": "neutral",
            "margin_frac": 0.0,
        }

    # compare mode (A vs B)
    if top_lane["failed"] and bottom_lane["failed"]:
        if winner == "bottom":
            return {
                "winner": "bottom",
                "banner": "LANE B LEADS (BOTH DRIFTED)",
                "tone": "bad",
                "margin_frac": margin_frac,
            }
        if winner == "top":
            return {
                "winner": "top",
                "banner": "LANE A LEADS (BOTH DRIFTED)",
                "tone": "bad",
                "margin_frac": margin_frac,
            }
        return {
            "winner": "tie",
            "banner": "DOUBLE DRIFT FAULT",
            "tone": "bad",
            "margin_frac": 0.0,
        }
    if winner == "bottom":
        if bottom_lane["failed"]:
            return {
                "winner": "bottom",
                "banner": f"LANE B HIGHER SCORE (DRIFT @ T{bottom_lane['first_failure_turn']})",
                "tone": "warn",
                "margin_frac": margin_frac,
            }
        return {
            "winner": "bottom",
            "banner": "LANE B WINS",
            "tone": "good",
            "margin_frac": margin_frac,
        }
    if winner == "top":
        if top_lane["failed"]:
            return {
                "winner": "top",
                "banner": f"LANE A HIGHER SCORE (DRIFT @ T{top_lane['first_failure_turn']})",
                "tone": "warn",
                "margin_frac": margin_frac,
            }
        return {
            "winner": "top",
            "banner": "LANE A WINS",
            "tone": "warn",
            "margin_frac": margin_frac,
        }
    return {
        "winner": "tie",
        "banner": "DEAD HEAT // PHOTO FINISH",
        "tone": "neutral",
        "margin_frac": 0.0,
    }


def _pct_change(base: float, current: float) -> float | None:
    if base <= 0:
        return None
    return ((current - base) / base) * 100.0


def _fmt_signed_pct(val: float | None, *, invert_good: bool = False) -> tuple[str, str]:
    if val is None or abs(val) < 0.05:
        return "0.0%", "neutral"
    if invert_good:
        cls = "good" if val < 0 else "bad"
    else:
        cls = "good" if val > 0 else "bad"
    return f"{val:+.1f}%", cls


def _fmt_saved_pct(base: float, current: float, *, unit_word: str) -> tuple[str, str]:
    if base <= 0:
        if current <= 0:
            return "0.0%", "neutral"
        return "+NEW", "warn"
    saved = ((base - current) / base) * 100.0
    if abs(saved) < 0.05:
        return "0.0%", "neutral"
    if saved > 0:
        return f"{saved:.1f}% {unit_word}", "good"
    return f"{abs(saved):.1f}% MORE", "bad"


def _fmt_integrity(lane: dict[str, Any]) -> tuple[str, str]:
    if lane["failed"]:
        ft = lane["first_failure_turn"] or "?"
        return f"DRIFT @ T{ft}", "bad"
    return f"{lane['intact_turns']}/{lane['total_turns']} INTACT", "good"


def _fmt_in_out_split_line(lane: dict[str, Any]) -> str:
    share = float(lane.get("out_token_share_pct") or 0.0)
    return (
        f"In: {int(lane['input_tokens']):,} | Out: {int(lane['output_tokens']):,} "
        f"({share:.1f}% of tokens)"
    )


def _fmt_track_load(lane: dict[str, Any]) -> str:
    track = str(lane.get("track") or "sql").upper()
    load_raw = str(lane.get("load") or "stage2").upper()
    if load_raw.startswith("STAGE") and len(load_raw) > 5 and load_raw[5].isdigit():
        load_label = f"STAGE {load_raw[5:]}"
    else:
        load_label = load_raw
    return f"{track} // {load_label}"


def _build_timeslip_payload(
    *,
    race_mode: RaceMode,
    top_lane: dict[str, Any] | None,
    bottom_lane: dict[str, Any],
    chart_relpath: str,
) -> dict[str, Any]:
    verdict = _compute_race_verdict(race_mode, top_lane, bottom_lane)
    mode_titles: dict[RaceMode, str] = {
        "compare": "A VS B SHOOTOUT",
        "ghost": "GHOST CHALLENGE",
        "solo": "SOLO TEST & TUNE",
    }
    return {
        "race_mode": race_mode,
        "mode_title": mode_titles[race_mode],
        "track_load": _fmt_track_load(bottom_lane),
        "chart_relpath": chart_relpath,
        "top_lane": top_lane,
        "bottom_lane": bottom_lane,
        "verdict": verdict,
    }


def _render_receipt_html(payload: dict[str, Any]) -> str:
    race_mode: RaceMode = payload["race_mode"]
    top = payload["top_lane"]
    bot = payload["bottom_lane"]
    verdict = payload["verdict"]
    chart_relpath = payload["chart_relpath"]

    has_two = top is not None
    bot_int_text, bot_int_cls = _fmt_integrity(bot)

    if has_two:
        top_int_text, top_int_cls = _fmt_integrity(top)
        ps_pct = _pct_change(float(top["polyscore"]), float(bot["polyscore"]))
        ps_delta_txt, ps_delta_cls = _fmt_signed_pct(ps_pct, invert_good=False)
        if ps_pct is None:
            ps_diff = int(bot["polyscore"]) - int(top["polyscore"])
            ps_delta_txt = f"{ps_diff:+d} PTS"
            ps_delta_cls = "good" if ps_diff > 0 else ("bad" if ps_diff < 0 else "neutral")

        tok_delta_txt, tok_delta_cls = _fmt_saved_pct(
            float(top["total_tokens"]),
            float(bot["total_tokens"]),
            unit_word="SAVED",
        )
        in_pct = _pct_change(float(top["input_tokens"]), float(bot["input_tokens"]))
        out_pct = _pct_change(float(top["output_tokens"]), float(bot["output_tokens"]))
        in_str = f"{in_pct:+.1f}%" if in_pct is not None else "0.0%"
        out_str = f"{out_pct:+.1f}%" if out_pct is not None else "0.0%"
        if in_pct is None and int(bot["input_tokens"]) > int(top["input_tokens"]):
            in_str = "+100.0%"
        if out_pct is None and int(bot["output_tokens"]) > int(top["output_tokens"]):
            out_str = "+100.0%"
        in_abs_delta = int(bot["input_tokens"]) - int(top["input_tokens"])
        out_abs_delta = int(bot["output_tokens"]) - int(top["output_tokens"])
        in_out_delta = f"(IN {in_abs_delta:+,} / {in_str} | OUT {out_abs_delta:+,} / {out_str})"
        out_delta_cls = "good" if out_abs_delta < 0 else ("bad" if out_abs_delta > 0 else "neutral")
        out_delta_pill = f"{out_abs_delta:+,} / {out_str}"

        cost_delta_txt, cost_delta_cls = _fmt_saved_pct(
            float(top["total_cost_usd"]),
            float(bot["total_cost_usd"]),
            unit_word="SAVED",
        )
        lat_delta_txt, lat_delta_cls = _fmt_saved_pct(
            float(top["avg_latency_ms"]),
            float(bot["avg_latency_ms"]),
            unit_word="FASTER",
        )
        med_delta_txt, med_delta_cls = _fmt_saved_pct(
            float(top.get("median_latency_ms", top["avg_latency_ms"])),
            float(bot.get("median_latency_ms", bot["avg_latency_ms"])),
            unit_word="FASTER",
        )
        p95_delta_txt, p95_delta_cls = _fmt_saved_pct(
            float(top.get("p95_latency_ms", top["avg_latency_ms"])),
            float(bot.get("p95_latency_ms", bot["avg_latency_ms"])),
            unit_word="FASTER",
        )
        wall_delta_txt, wall_delta_cls = _fmt_saved_pct(
            float(top.get("total_wall_ms", 0.0)),
            float(bot.get("total_wall_ms", 0.0)),
            unit_word="FASTER",
        )

        top_mode_badge = str(top.get("run_mode_badge") or "LIVE API")
        bot_mode_badge = str(bot.get("run_mode_badge") or "LIVE API")
        top_mode_cls = "mode-pill-sim" if top_mode_badge == "SIMULATED" else "mode-pill-live"
        bot_mode_cls = "mode-pill-sim" if bot_mode_badge == "SIMULATED" else "mode-pill-live"
        mode_mismatch_html = ""
        if top_mode_badge != bot_mode_badge:
            mode_mismatch_html = (
                f'<div class="mode-warn-slip">WARNING: MIXED MODES ({escape(top_mode_badge)} vs {escape(bot_mode_badge)})</div>'
            )

        top_badge = "PRIOR" if race_mode == "ghost" else "LANE A"
        bot_badge = "CURRENT" if race_mode == "ghost" else "LANE B"
        top_cls = "lane-ghost" if race_mode == "ghost" else "lane-a"

        if race_mode == "ghost":
            lane_header_html = (
                f'<div class="lane-tags">'
                f'<span class="lane-pill {top_cls}">{escape(top["display_name"])}</span>'
                f'<span class="lane-pill {top_mode_cls}">{escape(top_mode_badge)}</span>'
                f'<span class="vs-sep">VS</span>'
                f'<span class="lane-pill lane-b">{escape(bot["display_name"])}</span>'
                f'<span class="lane-pill {bot_mode_cls}">{escape(bot_mode_badge)}</span>'
                f'</div>'
                f'{mode_mismatch_html}'
            )
        else:
            lane_header_html = (
                f'<div class="lane-tags">'
                f'<span class="lane-pill {top_cls}">{escape(top_badge)}: {escape(top["display_name"])}</span>'
                f'<span class="lane-pill {top_mode_cls}">{escape(top_mode_badge)}</span>'
                f'<span class="vs-sep">VS</span>'
                f'<span class="lane-pill lane-b">{escape(bot_badge)}: {escape(bot["display_name"])}</span>'
                f'<span class="lane-pill {bot_mode_cls}">{escape(bot_mode_badge)}</span>'
                f'</div>'
                f'{mode_mismatch_html}'
            )

        hero_score_html = f"""
        <div class="hero-scores two-lane">
          <div class="score-col">
            <div class="score-label {top_cls}">{escape(top_badge)} POLYSCORE</div>
            <div class="score-big dim-score">{top["polyscore"]}</div>
            <div class="score-sub">/ 1000</div>
          </div>
          <div class="score-delta-col">
            <div class="delta-badge delta-{ps_delta_cls}">{escape(ps_delta_txt)}</div>
            <div class="delta-caption">DELTA</div>
          </div>
          <div class="score-col">
            <div class="score-label lane-b">{escape(bot_badge)} POLYSCORE</div>
            <div class="score-big">{bot["polyscore"]}</div>
            <div class="score-sub">/ 1000</div>
          </div>
        </div>
        <div class="scorecard-strip">
          <div class="sc-item">
            <span class="sc-key">STRUCTURAL TORQUE</span>
            <span class="sc-val">{top["structural_torque"]} -> <strong>{bot["structural_torque"]}</strong></span>
          </div>
          <div class="sc-item">
            <span class="sc-key">THERMAL GRADE</span>
            <span class="sc-val">{escape(top["thermal_grade"])} -> <strong>{escape(bot["thermal_grade"])}</strong></span>
          </div>
          <div class="sc-item">
            <span class="sc-key">INVARIANT INTEGRITY</span>
            <span class="sc-val"><span class="txt-{top_int_cls}">{escape(top_int_text)}</span> | <strong class="txt-{bot_int_cls}">{escape(bot_int_text)}</strong></span>
          </div>
        </div>"""

        metrics_rows: list[str] = [
            f"""<tr class="metric-main">
              <td class="m-key">TOTAL TOKENS</td>
              <td class="m-val">{top["total_tokens"]:,} -> <strong>{bot["total_tokens"]:,}</strong></td>
              <td class="m-delta"><span class="delta-pill delta-{tok_delta_cls}">{escape(tok_delta_txt)}</span></td>
            </tr>
            <tr class="metric-sub">
              <td class="m-key sub-key">IN / OUT SPLIT</td>
              <td class="m-val sub-val">{escape(_fmt_in_out_split_line(top))} -&gt; <strong>{escape(_fmt_in_out_split_line(bot))}</strong></td>
              <td class="m-delta sub-delta">{escape(in_out_delta)}</td>
            </tr>
            <tr class="metric-main">
              <td class="m-key">OUTPUT TOKENS</td>
              <td class="m-val">{top["output_tokens"]:,} -&gt; <strong>{bot["output_tokens"]:,}</strong></td>
              <td class="m-delta"><span class="delta-pill delta-{out_delta_cls}">{escape(out_delta_pill)}</span></td>
            </tr>""",
            f"""<tr class="metric-main">
              <td class="m-key">EST. COST</td>
              <td class="m-val">${top["total_cost_usd"]:.4f} -> <strong>${bot["total_cost_usd"]:.4f}</strong></td>
              <td class="m-delta"><span class="delta-pill delta-{cost_delta_cls}">{escape(cost_delta_txt)}</span></td>
            </tr>""",
            f"""<tr class="metric-main">
              <td class="m-key">AVG LATENCY</td>
              <td class="m-val">{top["avg_latency_ms"]:,.1f}ms -> <strong>{bot["avg_latency_ms"]:,.1f}ms</strong></td>
              <td class="m-delta"><span class="delta-pill delta-{lat_delta_cls}">{escape(lat_delta_txt)}</span></td>
            </tr>
            <tr class="metric-sub">
              <td class="m-key sub-key">MED / P95 / WALL</td>
              <td class="m-val sub-val">{top.get("median_latency_ms", 0.0):,.0f}/{top.get("p95_latency_ms", 0.0):,.0f}ms ({_fmt_wall_time(top.get("total_wall_ms", 0.0))}) -> <strong>{bot.get("median_latency_ms", 0.0):,.0f}/{bot.get("p95_latency_ms", 0.0):,.0f}ms ({_fmt_wall_time(bot.get("total_wall_ms", 0.0))})</strong></td>
              <td class="m-delta sub-delta">MED {escape(med_delta_txt)} | P95 {escape(p95_delta_txt)} | WALL {escape(wall_delta_txt)}</td>
            </tr>""",
            f"""<tr class="metric-main">
              <td class="m-key">MODELED WARM FLOOR</td>
              <td class="m-val">${top.get("cache_reality_warm_usd", 0.0):.4f} ({top.get("cache_reality_output_share_pct", 0.0):.0f}% out) -> <strong>${bot.get("cache_reality_warm_usd", 0.0):.4f} ({bot.get("cache_reality_output_share_pct", 0.0):.0f}% out)</strong></td>
              <td class="m-delta"><span class="sub-delta">STATIC PREFIX (NOT RECORDED)</span></td>
            </tr>""",
            f"""<tr class="metric-main">
              <td class="m-key">BSFC / BLOAT</td>
              <td class="m-val">{top["bsfc_avg"]:.1f}x ({top["bloat_turns"]}B) -> <strong>{bot["bsfc_avg"]:.1f}x ({bot["bloat_turns"]}B)</strong></td>
              <td class="m-delta"><span class="sub-delta">IN/OUT RATIO</span></td>
            </tr>""",
        ]

        if bot["payload_reduction_pct"] is not None or top["payload_reduction_pct"] is not None:
            top_pt = f"{top['payload_reduction_pct']:.1f}%" if top["payload_reduction_pct"] is not None else "STOCK"
            bot_pt = f"{bot['payload_reduction_pct']:.1f}%" if bot["payload_reduction_pct"] is not None else "STOCK"
            metrics_rows.append(
                f"""<tr class="metric-main">
                  <td class="m-key">PAYLOAD TRANSFORM</td>
                  <td class="m-val">{escape(top_pt)} -> <strong>{escape(bot_pt)}</strong></td>
                  <td class="m-delta"><span class="sub-delta">REDUCTION</span></td>
                </tr>"""
            )
    else:
        bot_mode_badge = str(bot.get("run_mode_badge") or "LIVE API")
        bot_mode_cls = "mode-pill-sim" if bot_mode_badge == "SIMULATED" else "mode-pill-live"
        lane_header_html = (
            f'<div class="lane-tags">'
            f'<span class="lane-pill lane-b">ACTIVE: {escape(bot["short_name"])}</span>'
            f'<span class="lane-pill {bot_mode_cls}">{escape(bot_mode_badge)}</span>'
            f'<span class="lane-pill lane-muted">SOLO CLASS</span>'
            f'</div>'
        )

        hero_score_html = f"""
        <div class="hero-scores solo-lane">
          <div class="score-col">
            <div class="score-label lane-b">POLYSCORE</div>
            <div class="score-big">{bot["polyscore"]}</div>
            <div class="score-sub">/ 1000</div>
          </div>
        </div>
        <div class="scorecard-strip">
          <div class="sc-item">
            <span class="sc-key">STRUCTURAL TORQUE</span>
            <span class="sc-val"><strong>{bot["structural_torque"]}</strong> / 1000</span>
          </div>
          <div class="sc-item">
            <span class="sc-key">THERMAL GRADE</span>
            <span class="sc-val"><strong>{escape(bot["thermal_grade"])}</strong></span>
          </div>
          <div class="sc-item">
            <span class="sc-key">INVARIANT INTEGRITY</span>
            <span class="sc-val"><strong class="txt-{bot_int_cls}">{escape(bot_int_text)}</strong></span>
          </div>
        </div>"""

        metrics_rows = [
            f"""<tr class="metric-main">
              <td class="m-key">TOTAL TOKENS</td>
              <td class="m-val"><strong>{bot["total_tokens"]:,}</strong></td>
              <td class="m-delta"><span class="sub-delta">TOTAL BURN</span></td>
            </tr>
            <tr class="metric-sub">
              <td class="m-key sub-key">IN / OUT SPLIT</td>
              <td class="m-val sub-val">{escape(_fmt_in_out_split_line(bot))}</td>
              <td class="m-delta sub-delta">SPLIT</td>
            </tr>""",
            f"""<tr class="metric-main">
              <td class="m-key">EST. COST</td>
              <td class="m-val"><strong>${bot["total_cost_usd"]:.4f}</strong></td>
              <td class="m-delta"><span class="sub-delta">USD</span></td>
            </tr>""",
            f"""<tr class="metric-main">
              <td class="m-key">AVG LATENCY</td>
              <td class="m-val"><strong>{bot["avg_latency_ms"]:,.1f}ms</strong></td>
              <td class="m-delta"><span class="sub-delta">PER TURN</span></td>
            </tr>
            <tr class="metric-sub">
              <td class="m-key sub-key">MED / P95 / WALL</td>
              <td class="m-val sub-val"><strong>{bot.get("median_latency_ms", 0.0):,.1f}ms</strong> / <strong>{bot.get("p95_latency_ms", 0.0):,.1f}ms</strong> / <strong>{_fmt_wall_time(bot.get("total_wall_ms", 0.0))}</strong></td>
              <td class="m-delta sub-delta">WALL TIME</td>
            </tr>""",
            f"""<tr class="metric-main">
              <td class="m-key">MODELED WARM FLOOR</td>
              <td class="m-val"><strong>${bot.get("cache_reality_warm_usd", 0.0):.4f}</strong> ({bot.get("cache_reality_output_share_pct", 0.0):.0f}% output share)</td>
              <td class="m-delta"><span class="sub-delta">STATIC PREFIX · NOT EST. COST</span></td>
            </tr>""",
            f"""<tr class="metric-main">
              <td class="m-key">BSFC / BLOAT</td>
              <td class="m-val"><strong>{bot["bsfc_avg"]:.1f}x</strong> ({bot["bloat_turns"]} BLOAT TURNS)</td>
              <td class="m-delta"><span class="sub-delta">IN/OUT RATIO</span></td>
            </tr>""",
        ]

        if bot["payload_reduction_pct"] is not None:
            metrics_rows.append(
                f"""<tr class="metric-main">
                  <td class="m-key">PAYLOAD TRANSFORM</td>
                  <td class="m-val"><strong>{bot["payload_reduction_pct"]:.1f}% SAVED</strong></td>
                  <td class="m-delta"><span class="delta-pill delta-good">TRIMMED</span></td>
                </tr>"""
            )

    footer_line = (
        f"HASH: {bot['workload_hash_short']} | "
        f"SEAL: {bot['integrity_seal_short']} | "
        f"{bot['finished_at'] or 'UTC'}"
    )

    return f"""
      <section class="receipt staging" id="timeSlipReceipt">
        <div class="receipt-print-bar" id="receiptPrintBar">PASS IN PROGRESS // PRINTING TIME SLIP AT FINISH...</div>
        <div class="receipt-content" id="receiptContent">
        <div class="receipt-top-edge"></div>
        <div class="receipt-head">
          <div class="receipt-brand">POLYDYNO TIME SLIP</div>
          <div class="receipt-meta">{escape(payload["mode_title"])} | {escape(payload["track_load"])}</div>
          {lane_header_html}
        </div>
        <div class="tear-line"></div>
        <div class="hero-block">
          <div class="verdict-banner verdict-{escape(verdict['tone'])}" id="verdictBanner">{escape(verdict["banner"])}</div>
          {hero_score_html}
        </div>
        <div class="tear-line"></div>
        <div class="metrics-table-scroll">
          <table class="metrics-table" aria-label="Time Slip Metrics">
            <tbody>
              {"".join(metrics_rows)}
            </tbody>
          </table>
        </div>
        <div class="tear-line"></div>
        <div class="receipt-foot">
          <div class="verify-line">{escape(footer_line)}</div>
          <a class="full-report-btn" href="{escape(chart_relpath)}">OPEN FULL DYNO SHEET -&gt;</a>
        </div>
        </div>
      </section>"""


def render_timeslip_html(
    *,
    race_mode: RaceMode,
    top_lane: dict[str, Any] | None,
    bottom_lane: dict[str, Any],
    chart_filename: str,
) -> str:
    """Build a 100% self-contained 1980s pixelated drag-strip Time Slip HTML document."""
    chart_relpath = f"./{Path(chart_filename).name}"
    payload = _build_timeslip_payload(
        race_mode=race_mode,
        top_lane=top_lane,
        bottom_lane=bottom_lane,
        chart_relpath=chart_relpath,
    )
    js_payload = _js_json(payload)
    receipt_html = _render_receipt_html(payload)
    page_title = _clean_text(f"Polydyno Time Slip | {payload['mode_title']} | {payload['track_load']}")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{escape(page_title)}</title>
  <style>
    :root {{
      --bg: #0b0d10;
      --panel: #11151c;
      --panel-alt: #161c26;
      --border: #263041;
      --text: #e6edf3;
      --muted: #8b949e;
      --amber: #f59e0b;
      --green: #22c55e;
      --red: #ef4444;
      --cyan: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    html {{ overflow-x: clip; }}
    body {{
      margin: 0;
      padding: 18px 14px 36px;
      background: radial-gradient(circle at 50% 0%, #151b26 0%, var(--bg) 62%);
      color: var(--text);
      font-family: ui-monospace, "Cascadia Mono", "SFMono-Regular", Menlo, Consolas, monospace;
      line-height: 1.45;
      min-height: 100vh;
      overflow-x: clip;
      max-width: 100vw;
    }}
    .wrap {{
      max-width: 860px;
      margin: 0 auto;
      min-width: 0;
    }}
    .stage-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
      min-width: 0;
      max-width: 100%;
    }}
    .stage-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .stage-title {{
      color: var(--amber);
      font-weight: 700;
    }}
    .canvas-shell {{
      position: relative;
      background: #07090d;
      border: 2px solid #222b3a;
      border-radius: 6px;
      overflow: hidden;
      cursor: pointer;
    }}
    .canvas-shake {{
      position: relative;
      width: 100%;
    }}
    canvas#dragStrip {{
      display: block;
      width: 100%;
      height: auto;
      aspect-ratio: 420 / 200;
      image-rendering: pixelated;
      image-rendering: crisp-edges;
    }}
    .track-overlay {{
      position: absolute;
      left: 0;
      right: 0;
      top: 0;
      height: 100%;
      pointer-events: none;
      font-family: Consolas, "Courier New", monospace;
    }}
    .wall-marker {{
      position: absolute;
      top: 36.5%;
      transform: translate(-50%, -50%);
      font-size: 9px;
      line-height: 1;
      font-weight: 800;
      letter-spacing: 0.04em;
      color: #94a3b8;
      text-shadow: 0 1px 0 #000;
    }}
    .wall-marker.fin {{
      color: #fbbf24;
      transform: translate(-98%, -50%);
    }}
    .tower-scores {{
      position: absolute;
      inset: 0;
      pointer-events: none;
    }}
    .tower-scores #towerTop,
    .tower-scores #towerBot {{
      position: absolute;
      display: flex;
      align-items: center;
      justify-content: center;
      text-align: center;
      line-height: 1;
      padding: 0;
      margin: 0;
      overflow: hidden;
      white-space: nowrap;
      font-size: clamp(7px, 1.65vw, 9px);
      font-weight: 800;
      font-variant-numeric: tabular-nums;
      text-shadow: 0 1px 0 #000;
      box-sizing: border-box;
    }}
    .tower-scores .score-top {{ color: #38bdf8; }}
    .tower-scores .score-lane-a {{ color: #fbbf24; }}
    .tower-scores .score-bot {{ color: #22c55e; }}
    .tower-scores .score-off {{ color: #334155; }}
    .tower-scores .score-fail {{ color: #ef4444; }}
    .car-badge {{
      position: absolute;
      transform: translate(-50%, -115%);
      font-size: 9px;
      font-weight: 800;
      letter-spacing: 0.06em;
      padding: 2px 6px;
      border-radius: 3px;
      white-space: nowrap;
      text-shadow: none;
      border: 1px solid rgba(0, 0, 0, 0.45);
    }}
    .car-badge.blown {{
      transform: translate(-50%, -108%);
      padding: 1px 5px;
      font-size: 8px;
      letter-spacing: 0.05em;
      background: rgba(220, 38, 38, 0.95);
      color: #fff;
    }}
    .car-badge.blown.lane-bot {{
      transform: translate(-50%, calc(-108% + 3px));
    }}
    .car-badge.finish {{
      background: rgba(34, 197, 94, 0.92);
      color: #052e16;
    }}
    .solo-banner {{
      position: absolute;
      left: 50%;
      top: 46%;
      transform: translateX(-50%);
      font-size: 9px;
      font-weight: 700;
      letter-spacing: 0.05em;
      color: #64748b;
      text-shadow: 0 1px 0 #000;
    }}
    .burn-hud {{
      position: absolute;
      left: 0;
      right: 0;
      bottom: 0;
      height: 16%;
      background: #0b0e14;
      border-top: 1px solid #222b3a;
      pointer-events: none;
      font-family: Consolas, "Courier New", monospace;
      font-size: 11px;
      font-weight: 800;
      color: #cbd5e1;
      padding: 3px 8px 4px;
      box-sizing: border-box;
    }}
    .burn-row {{
      display: flex;
      align-items: center;
      gap: 8px;
      height: 50%;
    }}
    .burn-row .burn-label {{
      flex: 0 0 92px;
      color: #94a3b8;
      letter-spacing: 0.04em;
    }}
    .burn-row .burn-track {{
      flex: 1;
      height: 9px;
      background: #161d29;
      border-radius: 2px;
      overflow: hidden;
      position: relative;
    }}
    .burn-row .burn-fill {{
      height: 100%;
      border-radius: 2px;
    }}
    .burn-row .burn-tok {{
      flex: 0 0 88px;
      text-align: right;
      color: #f1f5f9;
      font-variant-numeric: tabular-nums;
    }}
    .receipt-print-bar {{
      display: none;
      margin: 0 -20px 12px;
      padding: 10px 14px;
      background: linear-gradient(90deg, #1a2333, #0f1724);
      border-bottom: 1px solid #2b3648;
      text-align: center;
      font-size: 11px;
      font-weight: 800;
      letter-spacing: 0.12em;
      color: var(--amber);
    }}
    .receipt.staging .receipt-print-bar {{
      display: block;
    }}
    .receipt-content {{
      min-width: 0;
      max-width: 100%;
      transition: filter 0.45s ease, opacity 0.45s ease, max-height 0.55s ease;
    }}
    .receipt.staging .receipt-content {{
      filter: blur(9px);
      opacity: 0.14;
      max-height: 96px;
      overflow: hidden;
      pointer-events: none;
      user-select: none;
    }}
    .receipt.revealed .receipt-content {{
      filter: none;
      opacity: 1;
      max-height: 4000px;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-top: 10px;
    }}
    .btn-group {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    button.ctrl-btn {{
      appearance: none;
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 12px;
      font-family: inherit;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      cursor: pointer;
      transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease;
    }}
    button.ctrl-btn:hover {{
      border-color: var(--amber);
      color: var(--amber);
    }}
    button.ctrl-btn:focus {{
      outline: none;
    }}
    button.ctrl-btn:focus-visible {{
      outline: 2px solid #f59e0b;
      outline-offset: 2px;
    }}
    button.ctrl-btn.sfx-on {{
      border-color: var(--green);
      color: var(--green);
      background: rgba(34, 197, 94, 0.12);
    }}
    .skip-hint {{
      font-size: 11px;
      color: var(--muted);
      letter-spacing: 0.05em;
    }}
    .receipt {{
      margin: 18px auto 0;
      max-width: 680px;
      width: 100%;
      min-width: 0;
      background: linear-gradient(180deg, #131821 0%, #0f131b 100%);
      border: 1px solid #2b3648;
      border-radius: 8px;
      padding: 0 20px 20px;
      box-shadow: 0 18px 40px rgba(0, 0, 0, 0.5);
      transition: opacity 0.35s ease, transform 0.35s ease;
      overflow-x: clip;
    }}
    .receipt.staging {{
      opacity: 0.92;
      transform: translateY(2px);
    }}
    .receipt.revealed {{
      opacity: 1;
      transform: translateY(0);
    }}
    .receipt-top-edge {{
      height: 6px;
      margin: 0 -20px 14px;
      background: repeating-linear-gradient(
        90deg,
        var(--amber) 0 14px,
        #1f2937 14px 28px
      );
      border-radius: 7px 7px 0 0;
    }}
    .receipt-head {{
      text-align: center;
    }}
    .receipt-brand {{
      font-size: 18px;
      font-weight: 800;
      letter-spacing: 0.16em;
      color: var(--text);
    }}
    .receipt-meta {{
      margin-top: 3px;
      font-size: 11px;
      letter-spacing: 0.1em;
      color: var(--muted);
      text-transform: uppercase;
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .lane-tags {{
      margin-top: 10px;
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      align-items: center;
      gap: 8px;
      font-size: 11px;
      min-width: 0;
      max-width: 100%;
    }}
    .lane-pill {{
      padding: 3px 8px;
      border-radius: 4px;
      border: 1px solid var(--border);
      background: #0b0f16;
      font-weight: 700;
      letter-spacing: 0.04em;
      max-width: 100%;
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .lane-a {{ color: #cbd5e1; border-color: #475569; }}
    .lane-b {{ color: var(--amber); border-color: rgba(245, 158, 11, 0.5); }}
    .lane-ghost {{ color: var(--cyan); border-color: rgba(56, 189, 248, 0.5); }}
    .lane-muted {{ color: var(--muted); }}
    .mode-pill-sim {{ color: var(--amber); border-color: rgba(245, 158, 11, 0.6); background: rgba(245, 158, 11, 0.14); }}
    .mode-pill-live {{ color: var(--green); border-color: rgba(34, 197, 94, 0.6); background: rgba(34, 197, 94, 0.14); }}
    .mode-warn-slip {{
      margin-top: 8px;
      padding: 4px 10px;
      border-radius: 4px;
      font-size: 11px;
      font-weight: 800;
      letter-spacing: 0.08em;
      color: var(--red);
      border: 1px solid rgba(239, 68, 68, 0.65);
      background: rgba(239, 68, 68, 0.16);
    }}
    .vs-sep {{ color: var(--muted); font-weight: 700; }}
    .tear-line {{
      margin: 14px 0;
      border-top: 2px dashed #2a364a;
    }}
    .hero-block {{
      text-align: center;
    }}
    .verdict-banner {{
      display: inline-block;
      padding: 5px 14px;
      border-radius: 4px;
      font-size: 13px;
      font-weight: 800;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      margin-bottom: 12px;
      border: 1px solid var(--border);
    }}
    .verdict-good {{ color: var(--green); border-color: rgba(34, 197, 94, 0.55); background: rgba(34, 197, 94, 0.1); }}
    .verdict-warn {{ color: var(--amber); border-color: rgba(245, 158, 11, 0.55); background: rgba(245, 158, 11, 0.1); }}
    .verdict-bad {{ color: var(--red); border-color: rgba(239, 68, 68, 0.6); background: rgba(239, 68, 68, 0.12); }}
    .verdict-neutral {{ color: var(--cyan); border-color: rgba(56, 189, 248, 0.5); background: rgba(56, 189, 248, 0.1); }}
    .hero-scores {{
      display: flex;
      justify-content: center;
      align-items: center;
      gap: 24px;
      margin: 4px 0 14px;
    }}
    .score-col {{
      min-width: 0;
      max-width: 100%;
      flex: 1 1 120px;
    }}
    .score-label {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.1em;
    }}
    .score-big {{
      font-size: 46px;
      font-weight: 900;
      line-height: 1.05;
      color: var(--text);
      font-variant-numeric: tabular-nums;
    }}
    .score-big.dim-score {{
      color: #b8c4d4;
    }}
    .score-sub {{
      font-size: 11px;
      color: var(--muted);
    }}
    .score-delta-col {{
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 4px;
    }}
    .delta-badge {{
      padding: 4px 10px;
      border-radius: 4px;
      font-size: 13px;
      font-weight: 800;
      font-variant-numeric: tabular-nums;
    }}
    .delta-caption {{
      font-size: 10px;
      letter-spacing: 0.1em;
      color: var(--muted);
    }}
    .delta-good {{ color: var(--green); background: rgba(34, 197, 94, 0.14); border: 1px solid rgba(34, 197, 94, 0.45); }}
    .delta-bad {{ color: var(--red); background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.45); }}
    .delta-warn {{ color: var(--amber); background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.45); }}
    .delta-neutral {{ color: var(--muted); background: rgba(139, 148, 158, 0.12); border: 1px solid #334155; }}
    .scorecard-strip {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      background: #0b0e14;
      border: 1px solid #222c3c;
      border-radius: 6px;
      padding: 10px 8px;
      text-align: center;
    }}
    .sc-item {{
      display: flex;
      flex-direction: column;
      gap: 3px;
      min-width: 0;
    }}
    .sc-key {{
      font-size: 10px;
      letter-spacing: 0.08em;
      color: var(--muted);
    }}
    .sc-val {{
      font-size: 12px;
      color: var(--text);
      font-variant-numeric: tabular-nums;
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .txt-good {{ color: var(--green); }}
    .txt-bad {{ color: var(--red); }}
    .metrics-table-scroll {{
      overflow-x: auto;
      max-width: 100%;
      -webkit-overflow-scrolling: touch;
    }}
    .metrics-table {{
      width: 100%;
      min-width: 520px;
      border-collapse: collapse;
      font-variant-numeric: tabular-nums;
      table-layout: fixed;
    }}
    .metrics-table td {{
      padding: 6px 4px;
      vertical-align: middle;
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .metrics-table tr.metric-main td {{
      border-bottom: 1px dotted #253044;
      font-size: 13px;
    }}
    .metrics-table tr.metric-sub td {{
      padding-top: 2px;
      padding-bottom: 7px;
      border-bottom: 1px dotted #253044;
      font-size: 11px;
      color: var(--muted);
    }}
    .metrics-table tr:last-child td {{
      border-bottom: none;
    }}
    .m-key {{
      color: var(--muted);
      letter-spacing: 0.06em;
      font-weight: 700;
      width: 34%;
    }}
    .sub-key {{
      padding-left: 12px !important;
      font-weight: 600;
      color: #6e7a8a;
    }}
    .m-val {{
      color: var(--text);
      text-align: right;
      width: 40%;
    }}
    .sub-val {{
      color: var(--muted);
    }}
    .m-delta {{
      text-align: right;
      width: 26%;
    }}
    .delta-pill {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.04em;
    }}
    .sub-delta {{
      font-size: 11px;
      color: var(--muted);
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .receipt-foot {{
      text-align: center;
    }}
    .verify-line {{
      font-size: 11px;
      color: var(--muted);
      letter-spacing: 0.04em;
      margin-bottom: 14px;
      word-break: break-all;
    }}
    .full-report-btn {{
      display: inline-block;
      width: 100%;
      text-align: center;
      text-decoration: none;
      background: var(--amber);
      color: #0b0d10;
      font-weight: 900;
      font-size: 14px;
      letter-spacing: 0.1em;
      padding: 12px 18px;
      border-radius: 6px;
      border: 2px solid #fbbf24;
      transition: transform 0.12s ease, background 0.12s ease;
    }}
    .full-report-btn:hover {{
      background: #fbbf24;
      transform: translateY(-1px);
    }}
    @media (max-width: 600px) {{
      .scorecard-strip {{ grid-template-columns: 1fr; }}
      .hero-scores {{ flex-direction: column; gap: 10px; }}
      .score-big {{ font-size: 38px; }}
    }}
  </style>
</head>
<body>
  <main class="wrap">
    <section class="stage-card">
      <div class="stage-bar">
        <span class="stage-title">POLYCRACKER NIGHT DRAG STRIP // 1/4 MILE BENCHMARK</span>
        <span id="stageStatus">STAGING...</span>
      </div>
      <div class="canvas-shell" id="canvasShell">
        <div class="canvas-shake" id="canvasShake">
          <canvas id="dragStrip" width="420" height="200"></canvas>
          <div class="track-overlay" id="trackOverlay" aria-hidden="true">
            <div id="wallMarkers"></div>
            <div class="tower-scores" id="towerScores">
              <span id="towerTop" class="score-off">---</span>
              <span id="towerBot" class="score-off">---</span>
            </div>
            <div id="soloBanner" class="solo-banner" style="display:none;">SOLO TEST &amp; TUNE // NO PRIOR GHOST IN CLASS</div>
            <div id="carBadgeTop" class="car-badge" style="display:none;"></div>
            <div id="carBadgeBot" class="car-badge" style="display:none;"></div>
          </div>
          <div id="burnHud" class="burn-hud"></div>
        </div>
      </div>
      <div class="controls">
        <div class="btn-group">
          <button type="button" class="ctrl-btn" id="replayBtn">Replay Pass [R]</button>
          <button type="button" class="ctrl-btn" id="sfxBtn">SFX: OFF</button>
        </div>
        <span class="skip-hint">CLICK TRACK OR PRESS SPACE / ENTER TO SKIP</span>
      </div>
    </section>
    {receipt_html}
  </main>

  <script id="timeslip-data" type="application/json">{js_payload}</script>
  <script>
    (function () {{
      "use strict";
      var DATA = JSON.parse(document.getElementById("timeslip-data").textContent);
      var canvas = document.getElementById("dragStrip");
      var ctx = canvas.getContext("2d");
      ctx.imageSmoothingEnabled = false;

      var W = 420;
      var H = 200;
      var STAGE_DURATION = 1.5;
      var PULL_DURATION = 4.0;
      var SHUTDOWN_DURATION = 0.95;
      var FINISH_DURATION = 0.4;
      var FIN_FIREWORK_TAIL = 3.15;
      var FIREWORK_STAGGER = 0.26;
      var TOWER_READOUT_W = 28;
      var TOWER_READOUT_H = 16;
      var TOWER_READOUT_X_INSET = 1;
      var RECEIPT_DELAY_AFTER_FIN = 0.88;
      var TOTAL_DURATION = STAGE_DURATION + PULL_DURATION + SHUTDOWN_DURATION + FIN_FIREWORK_TAIL;
      var SHIFT_MARKS = [0.21, 0.48, 0.74];
      var GEAR_RPM_LO = [75, 118, 155, 195];
      var GEAR_RPM_HI = [215, 198, 232, 258];

      var START_X = 62;
      var FINISH_X = 346;
      var TRACK_SPAN = FINISH_X - START_X;
      var LINE_OFFSET = 26;
      var CAR_NOSE_LEAD = 29;
      var WINNER_PARK_CX = W - 5 - CAR_NOSE_LEAD;
      var RUNNER_PARK_CX = WINNER_PARK_CX - 44;
      var finCrossAt = null;
      var receiptRevealAt = null;
      var TOP_LANE_Y = 98;
      var BOT_LANE_Y = 142;
      var PARTICLE_CLIP_Y = 167;

      var replayBtn = document.getElementById("replayBtn");
      var sfxBtn = document.getElementById("sfxBtn");
      var canvasShell = document.getElementById("canvasShell");
      var stageStatus = document.getElementById("stageStatus");
      var receiptEl = document.getElementById("timeSlipReceipt");

      var sfxEnabled = false;
      var audioCtx = null;
      var engineOscA = null;
      var engineOscB = null;
      var engineSub = null;
      var engineFilter = null;
      var engineGain = null;
      var idleOscA = null;
      var idleOscB = null;
      var idleFilter = null;
      var idleGain = null;
      var noiseBuffer = null;

      var animId = null;
      var startTs = 0;
      var elapsed = 0;
      var finished = false;
      var animEndTime = TOTAL_DURATION;
      var passEndAt = null;
      var shakeT = 0;
      var flashT = 0;
      var particles = [];
      var fireworks = [];
      var triggeredEvents = {{}};

      var canvasShake = document.getElementById("canvasShake");
      var wallMarkersEl = document.getElementById("wallMarkers");
      var towerTopEl = document.getElementById("towerTop");
      var towerBotEl = document.getElementById("towerBot");
      var soloBannerEl = document.getElementById("soloBanner");
      var carBadgeTopEl = document.getElementById("carBadgeTop");
      var carBadgeBotEl = document.getElementById("carBadgeBot");
      var burnHudEl = document.getElementById("burnHud");

      function ensureAudio() {{
        if (!sfxEnabled) return null;
        var AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return null;
        if (!audioCtx) {{
          audioCtx = new AC();
        }}
        if (audioCtx.state === "suspended") {{
          audioCtx.resume();
        }}
        if (!noiseBuffer && audioCtx) {{
          var len = Math.floor(audioCtx.sampleRate * 0.6);
          noiseBuffer = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
          var ch = noiseBuffer.getChannelData(0);
          for (var i = 0; i < len; i++) {{
            ch[i] = Math.random() * 2 - 1;
          }}
        }}
        return audioCtx;
      }}

      function stopStagingIdleAudio() {{
        [idleOscA, idleOscB].forEach(function (node) {{
          if (node) {{
            try {{ node.stop(); }} catch (e) {{}}
            try {{ node.disconnect(); }} catch (e) {{}}
          }}
        }});
        idleOscA = idleOscB = null;
        if (idleFilter) {{
          try {{ idleFilter.disconnect(); }} catch (e) {{}}
          idleFilter = null;
        }}
        if (idleGain) {{
          try {{ idleGain.disconnect(); }} catch (e) {{}}
          idleGain = null;
        }}
      }}

      function stopEngineAudio() {{
        stopStagingIdleAudio();
        [engineOscA, engineOscB, engineSub].forEach(function (node) {{
          if (node) {{
            try {{ node.stop(); }} catch (e) {{}}
            try {{ node.disconnect(); }} catch (e) {{}}
          }}
        }});
        engineOscA = engineOscB = engineSub = null;
        if (engineFilter) {{
          try {{ engineFilter.disconnect(); }} catch (e) {{}}
          engineFilter = null;
        }}
        if (engineGain) {{
          try {{ engineGain.disconnect(); }} catch (e) {{}}
          engineGain = null;
        }}
      }}

      function startStagingIdleAudio() {{
        stopStagingIdleAudio();
        var ac = ensureAudio();
        if (!ac) return;
        var now = ac.currentTime;
        idleOscA = ac.createOscillator();
        idleOscB = ac.createOscillator();
        idleFilter = ac.createBiquadFilter();
        idleGain = ac.createGain();
        idleOscA.type = "sawtooth";
        idleOscB.type = "sawtooth";
        idleOscA.frequency.setValueAtTime(52, now);
        idleOscB.frequency.setValueAtTime(54.5, now);
        idleFilter.type = "lowpass";
        idleFilter.frequency.setValueAtTime(360, now);
        idleFilter.Q.setValueAtTime(1.4, now);
        idleGain.gain.setValueAtTime(0.028, now);
        idleOscA.connect(idleFilter);
        idleOscB.connect(idleFilter);
        idleFilter.connect(idleGain);
        idleGain.connect(ac.destination);
        idleOscA.start(now);
        idleOscB.start(now);
      }}

      function playStagingThrottleBlip() {{
        var ac = ensureAudio();
        if (!ac) return;
        var now = ac.currentTime;
        var dur = 0.22;
        var osc = ac.createOscillator();
        var filt = ac.createBiquadFilter();
        var gain = ac.createGain();
        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(65, now);
        osc.frequency.linearRampToValueAtTime(185, now + dur * 0.42);
        osc.frequency.linearRampToValueAtTime(65, now + dur);
        filt.type = "lowpass";
        filt.Q.setValueAtTime(2.2, now);
        filt.frequency.setValueAtTime(320, now);
        filt.frequency.linearRampToValueAtTime(1400, now + dur * 0.45);
        filt.frequency.linearRampToValueAtTime(380, now + dur);
        gain.gain.setValueAtTime(0.001, now);
        gain.gain.linearRampToValueAtTime(0.1, now + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, now + dur);
        osc.connect(filt);
        filt.connect(gain);
        gain.connect(ac.destination);
        osc.start(now);
        osc.stop(now + dur + 0.05);
      }}

      function playTone(freq, dur, type, vol, slideTo) {{
        var ac = ensureAudio();
        if (!ac) return;
        var now = ac.currentTime;
        var osc = ac.createOscillator();
        var gain = ac.createGain();
        osc.type = type || "square";
        osc.frequency.setValueAtTime(freq, now);
        if (slideTo) {{
          osc.frequency.exponentialRampToValueAtTime(Math.max(40, slideTo), now + dur);
        }}
        gain.gain.setValueAtTime(vol || 0.08, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + dur);
        osc.connect(gain);
        gain.connect(ac.destination);
        osc.start(now);
        osc.stop(now + dur + 0.02);
      }}

      function playNoise(dur, filterFreq, vol, qVal) {{
        var ac = ensureAudio();
        if (!ac || !noiseBuffer) return;
        var now = ac.currentTime;
        var src = ac.createBufferSource();
        src.buffer = noiseBuffer;
        var filter = ac.createBiquadFilter();
        filter.type = "bandpass";
        filter.frequency.setValueAtTime(filterFreq || 1200, now);
        filter.Q.setValueAtTime(qVal || 1.2, now);
        var gain = ac.createGain();
        gain.gain.setValueAtTime(vol || 0.08, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + dur);
        src.connect(filter);
        filter.connect(gain);
        gain.connect(ac.destination);
        src.start(now);
        src.stop(now + dur + 0.02);
      }}

      function pullFracToRpm(pullFrac) {{
        var gear = 0;
        while (gear < 3 && pullFrac >= SHIFT_MARKS[gear]) gear += 1;
        var segStart = gear === 0 ? 0 : SHIFT_MARKS[gear - 1];
        var segEnd = gear < 3 ? SHIFT_MARKS[gear] : 1.0;
        var local = (pullFrac - segStart) / Math.max(0.001, segEnd - segStart);
        local = Math.max(0, Math.min(1, local));
        if (gear === 0) local = Math.pow(local, 0.82);
        var lo = GEAR_RPM_LO[gear];
        var hi = GEAR_RPM_HI[gear];
        return lo + (hi - lo) * local;
      }}

      function rpmToFilterHz(rpm) {{
        var t = Math.max(0, Math.min(1, (rpm - 75) / (258 - 75)));
        return 450 + t * (2200 - 450);
      }}

      function stopEngineIfNoActivePull() {{
        var topLive = topProfile && !topProfile.blown;
        var botLive = botProfile && !botProfile.blown;
        if (!topLive && !botLive) stopEngineAudio();
      }}

      function startEngineAudio() {{
        stopStagingIdleAudio();
        [engineOscA, engineOscB, engineSub].forEach(function (node) {{
          if (node) {{
            try {{ node.stop(); }} catch (e) {{}}
            try {{ node.disconnect(); }} catch (e) {{}}
          }}
        }});
        engineOscA = engineOscB = engineSub = null;
        var ac = ensureAudio();
        if (!ac) return;
        var now = ac.currentTime;
        engineOscA = ac.createOscillator();
        engineOscB = ac.createOscillator();
        engineSub = ac.createOscillator();
        engineFilter = ac.createBiquadFilter();
        engineGain = ac.createGain();
        engineOscA.type = "sawtooth";
        engineOscB.type = "sawtooth";
        engineSub.type = "square";
        engineOscA.frequency.setValueAtTime(75, now);
        engineOscB.frequency.setValueAtTime(76.5, now);
        engineSub.frequency.setValueAtTime(37, now);
        engineFilter.type = "lowpass";
        engineFilter.frequency.setValueAtTime(450, now);
        engineFilter.Q.setValueAtTime(2.5, now);
        engineGain.gain.setValueAtTime(0.075, now);
        engineOscA.connect(engineFilter);
        engineOscB.connect(engineFilter);
        engineSub.connect(engineFilter);
        engineFilter.connect(engineGain);
        engineGain.connect(ac.destination);
        engineOscA.start(now);
        engineOscB.start(now);
        engineSub.start(now);
        playNoise(0.16, 2600, 0.11, 1.8);
      }}

      function updateEngineAudio(pullFrac) {{
        if (!sfxEnabled || !engineOscA || !audioCtx) return;
        var rpm = pullFracToRpm(Math.min(1, pullFrac));
        engineOscA.frequency.setTargetAtTime(rpm, audioCtx.currentTime, 0.028);
        engineOscB.frequency.setTargetAtTime(rpm * 1.017, audioCtx.currentTime, 0.028);
        engineSub.frequency.setTargetAtTime(Math.max(28, rpm * 0.48), audioCtx.currentTime, 0.03);
        engineFilter.frequency.setTargetAtTime(rpmToFilterHz(rpm), audioCtx.currentTime, 0.032);
      }}

      function playNesExplosion() {{
        playNoise(0.22, 1650, 0.14, 1.1);
        setTimeout(function () {{
          if (sfxEnabled) playNoise(0.18, 380, 0.1, 0.9);
        }}, 40);
        playTone(58, 0.24, "square", 0.11, 32);
        setTimeout(function () {{
          if (sfxEnabled) playNoise(0.08, 2200, 0.05, 0.6);
        }}, 95);
      }}

      function laneFinishedClean(lane, profile, prog) {{
        if (!lane || !profile) return false;
        if (profile.blown) return false;
        return prog >= 1.0 && !lane.failed;
      }}

      function playEngineCutWithChutePop() {{
        var ac = ensureAudio();
        if (engineOscA && ac) {{
          var now = ac.currentTime;
          try {{
            engineOscA.frequency.cancelScheduledValues(now);
            engineOscB.frequency.cancelScheduledValues(now);
            engineOscA.frequency.setValueAtTime(engineOscA.frequency.value || 120, now);
            engineOscB.frequency.setValueAtTime(engineOscB.frequency.value || 122, now);
            engineOscA.frequency.exponentialRampToValueAtTime(42, now + 0.1);
            engineOscB.frequency.exponentialRampToValueAtTime(44, now + 0.1);
            if (engineFilter) {{
              engineFilter.frequency.setTargetAtTime(280, now, 0.08);
            }}
          }} catch (e) {{}}
          setTimeout(function () {{
            stopEngineAudio();
          }}, 110);
        }} else {{
          stopEngineAudio();
        }}
        playNoise(0.14, 520, 0.09, 0.95);
        playNoise(0.08, 180, 0.05, 0.7);
      }}

      function playVictoryFanfareOnly() {{
        var notes = [523.25, 659.25, 783.99, 1046.5];
        for (var i = 0; i < notes.length; i++) {{
          (function (idx, hz) {{
            setTimeout(function () {{
              if (sfxEnabled) playTone(hz, idx === 3 ? 0.28 : 0.1, "square", 0.07);
            }}, idx * 75);
          }})(i, notes[i]);
        }}
        playNoise(0.45, 1650, 0.07, 0.7);
      }}

      function playFinishFaultBuzzer() {{
        stopEngineAudio();
        playTone(220, 0.18, "square", 0.09, 130);
        setTimeout(function () {{
          if (sfxEnabled) playTone(145, 0.28, "sawtooth", 0.09, 88);
        }}, 170);
      }}

      function playFireworkPop() {{
        if (!sfxEnabled) return;
        playNoise(0.055, 1450, 0.055, 1.35);
        playTone(1480, 0.035, "square", 0.035);
      }}

      function computeLaneProfile(lane, isWinner, marginFrac) {{
        if (!lane) return null;
        var finishTime = isWinner ? 1.0 : Math.min(1.24, 1.0 + marginFrac * 0.78);
        var failFrac = null;
        var failTurn = null;
        if (lane.failed && lane.first_failure_turn) {{
          var ratio = lane.first_failure_turn / Math.max(lane.total_turns || 50, 1);
          failFrac = Math.max(0.06, Math.min(0.98, ratio));
          failTurn = lane.first_failure_turn;
        }} else if (lane.failed) {{
          failFrac = 0.55;
        }}
        return {{
          lane: lane,
          finishTime: finishTime,
          failFrac: failFrac,
          failTurn: failTurn,
          blown: false,
          fireT: 0,
          crossedFin: false,
          crossedAt: null,
        }};
      }}

      var winner = DATA.verdict.winner;
      var marginFrac = DATA.verdict.margin_frac || 0;
      var topProfile = computeLaneProfile(
        DATA.top_lane,
        winner === "top" || winner === "tie",
        marginFrac
      );
      var botProfile = computeLaneProfile(
        DATA.bottom_lane,
        winner === "bottom" || winner === "tie" || DATA.race_mode === "solo",
        marginFrac
      );

      function laneProgressAt(profile, pullT) {{
        if (!profile) return 0;
        if (pullT <= 0) return 0;
        if (profile.blown && profile.failFrac !== null) return profile.failFrac;
        var norm = pullT / profile.finishTime;
        var eased = Math.pow(Math.min(norm, 1.12), 1.12);
        if (profile.failFrac !== null && eased >= profile.failFrac) {{
          return profile.failFrac;
        }}
        return Math.max(0, Math.min(1.0, eased));
      }}

      function parkTargetCx(laneKey) {{
        if (DATA.race_mode === "solo") return WINNER_PARK_CX;
        if (winner === "tie") {{
          return laneKey === "top" ? RUNNER_PARK_CX + 8 : WINNER_PARK_CX;
        }}
        if (laneKey === "top") return winner === "top" ? WINNER_PARK_CX : RUNNER_PARK_CX;
        return winner === "bottom" ? WINNER_PARK_CX : RUNNER_PARK_CX;
      }}

      function laneSettleDepth(laneKey) {{
        return 1.0;
      }}

      function laneCanShutdown(lane, profile) {{
        return Boolean(lane && profile && !lane.failed && !profile.blown);
      }}

      function progToCarX(prog, laneKey) {{
        if (prog <= 1.0) return START_X + TRACK_SPAN * prog;
        var target = parkTargetCx(laneKey || "bottom");
        var settle = laneSettleDepth(laneKey || "bottom");
        var local = Math.min(1, (prog - 1.0) / Math.max(0.001, settle));
        return FINISH_X + (target - FINISH_X) * local;
      }}

      function laneVisualProg(profile, laneKey, lane, pullFrac, shutdownFrac) {{
        if (!profile) return 0;
        if (profile.blown && profile.failFrac !== null) return profile.failFrac;
        var pullT = Math.min(1.0, pullFrac);
        var trackProg = laneProgressAt(profile, pullT);
        if (!laneCanShutdown(lane, profile) || pullFrac < 1.0) return trackProg;
        var maxPullProg = laneProgressAt(profile, 1.0);
        if (maxPullProg < 1.0) {{
          trackProg = maxPullProg + (1.0 - maxPullProg) * (1 - Math.pow(1 - Math.min(1, shutdownFrac), 1.45));
        }}
        if (trackProg < 1.0) return trackProg;
        var ease = 1 - Math.pow(1 - Math.min(1, shutdownFrac), 2.15);
        return 1.0 + ease * laneSettleDepth(laneKey);
      }}

      function cleanFinishExpected() {{
        var topOk = DATA.top_lane && !DATA.top_lane.failed;
        var botOk = DATA.bottom_lane && !DATA.bottom_lane.failed;
        return topOk || botOk;
      }}

      function scheduleFireworksVolleys(tSec) {{
        if (!cleanFinishExpected()) return;
        var pocketLeft = [[98, 16], [112, 23], [104, 19]];
        var pocketMiddle = [[205, 18], [224, 25], [214, 14]];
        var pocketRight = [[298, 15], [318, 22], [308, 12]];
        var pocketMap = {{ LEFT: pocketLeft, MIDDLE: pocketMiddle, RIGHT: pocketRight }};
        var pocketUse = {{ LEFT: 0, MIDDLE: 0, RIGHT: 0 }};
        var pattern = ["LEFT", "MIDDLE", "RIGHT", "MIDDLE", "RIGHT", "LEFT", "RIGHT", "LEFT", "MIDDLE"];
        var colors = ["#f59e0b", "#22c55e", "#38bdf8", "#fef9c3", "#f59e0b", "#38bdf8", "#22c55e", "#fef08a", "#fef9c3"];
        for (var i = 0; i < 9; i++) {{
          var key = pattern[i];
          var slot = pocketUse[key] % pocketMap[key].length;
          pocketUse[key] += 1;
          var coord = pocketMap[key][slot];
          fireworks.push({{
            x: coord[0],
            y: coord[1],
            startAt: tSec + i * FIREWORK_STAGGER,
            color: colors[i],
            age: 0,
            life: 0.46,
            popped: false,
            trails: [],
          }});
        }}
      }}

      function stepFireworks(tSec, dt) {{
        for (var i = fireworks.length - 1; i >= 0; i--) {{
          var fw = fireworks[i];
          if (tSec < fw.startAt) continue;
          if (!fw.popped) {{
            fw.popped = true;
            playFireworkPop();
          }}
          fw.age = tSec - fw.startAt;
          if (fw.age > fw.life) {{
            fireworks.splice(i, 1);
            continue;
          }}
          if (Math.random() < 0.45 && fw.age > 0.08) {{
            fw.trails.push({{
              x: fw.x + (Math.random() * 10 - 5),
              y: fw.y + fw.age * 10 + Math.random() * 4,
              vy: 12 + Math.random() * 18,
              life: 0.22 + Math.random() * 0.18,
              maxLife: 0.35,
              color: fw.color,
            }});
          }}
          for (var t = fw.trails.length - 1; t >= 0; t--) {{
            var tr = fw.trails[t];
            tr.y += tr.vy * dt;
            tr.life -= dt;
            if (tr.life <= 0) fw.trails.splice(t, 1);
          }}
        }}
      }}

      function drawFireworks(tSec) {{
        var now = tSec;
        for (var i = 0; i < fireworks.length; i++) {{
          var fw = fireworks[i];
          if (now < fw.startAt) continue;
          var age = now - fw.startAt;
          if (age > fw.life) continue;
          var t = age / fw.life;
          var radius = 4 + Math.round(t * 20);
          var alpha = Math.max(0, 1 - t * 0.92);
          ctx.save();
          ctx.globalAlpha = alpha;
          var hues = [fw.color, "#fef08a", "#f8fafc", "#38bdf8", fw.color];
          for (var s = 0; s < 12; s++) {{
            var ang = (Math.PI * 2 * s) / 12 + age * 0.35;
            var px = Math.round(fw.x + Math.cos(ang) * radius);
            var py = Math.round(fw.y + Math.sin(ang) * radius * 0.82);
            if (py > 54) continue;
            ctx.fillStyle = hues[s % hues.length];
            ctx.fillRect(px, py, 2, 2);
            if (t < 0.42) {{
              ctx.fillRect(
                Math.round(fw.x + Math.cos(ang) * (radius * 0.5)),
                Math.round(fw.y + Math.sin(ang) * (radius * 0.42)),
                2,
                2
              );
            }}
          }}
          if (t < 0.2) {{
            ctx.fillStyle = "#fef9c3";
            ctx.fillRect(fw.x - 1, fw.y - 1, 4, 4);
          }}
          for (var tr = 0; tr < fw.trails.length; tr++) {{
            var trail = fw.trails[tr];
            if (trail.y > 54) continue;
            ctx.globalAlpha = Math.max(0, trail.life / trail.maxLife) * 0.85;
            ctx.fillStyle = trail.color;
            ctx.fillRect(Math.round(trail.x), Math.round(trail.y), 2, 2);
          }}
          ctx.restore();
        }}
      }}

      function handleFinCross(tSec, lane, profile, prog, laneKey) {{
        if (!laneCanShutdown(lane, profile)) return;
        if (prog < 1.0 || profile.crossedFin) return;
        profile.crossedFin = true;
        if (finCrossAt === null) finCrossAt = tSec;
        animEndTime = Math.max(animEndTime, tSec + FIN_FIREWORK_TAIL);
        if (receiptRevealAt === null) receiptRevealAt = tSec + RECEIPT_DELAY_AFTER_FIN;
        if (!triggeredEvents.engineCutFin) {{
          triggeredEvents.engineCutFin = true;
          playEngineCutWithChutePop();
        }}
        if (!triggeredEvents.victoryFanfare) {{
          triggeredEvents.victoryFanfare = true;
          playVictoryFanfareOnly();
          scheduleFireworksVolleys(tSec);
        }}
      }}

      function canvasXPct(x) {{
        return ((x / W) * 100).toFixed(3) + "%";
      }}

      function canvasYPct(y) {{
        return ((y / H) * 100).toFixed(4) + "%";
      }}

      function layoutTowerReadoutSlots() {{
        var fx = FINISH_X + LINE_OFFSET;
        var boxX = fx + TOWER_READOUT_X_INSET;
        function place(el, topY) {{
          if (!el) return;
          el.style.left = canvasXPct(boxX);
          el.style.width = canvasXPct(TOWER_READOUT_W);
          el.style.top = canvasYPct(topY);
          el.style.height = canvasYPct(TOWER_READOUT_H);
        }}
        place(towerTopEl, 22);
        place(towerBotEl, 41);
      }}

      function initTrackOverlay() {{
        var marks = [
          {{ label: "T10", frac: 0.2 }},
          {{ label: "T20", frac: 0.4 }},
          {{ label: "T30", frac: 0.6 }},
          {{ label: "T40", frac: 0.8 }},
          {{ label: "FIN", frac: 1.0 }},
        ];
        var html = "";
        for (var i = 0; i < marks.length; i++) {{
          var mx = START_X + 26 + TRACK_SPAN * marks[i].frac;
          var cls = marks[i].frac === 1.0 ? "wall-marker fin" : "wall-marker";
          html += '<span class="' + cls + '" style="left:' + canvasXPct(mx) + '">' + marks[i].label + "</span>";
        }}
        wallMarkersEl.innerHTML = html;
        layoutTowerReadoutSlots();
        if (DATA.race_mode === "solo") {{
          soloBannerEl.style.display = "block";
        }}
        var topTitle = DATA.top_lane
          ? (DATA.race_mode === "ghost" ? "GHOST BURN" : "LANE A BURN")
          : "LANE A BURN";
        var botTitle = DATA.race_mode === "compare" ? "LANE B BURN" : "ACTIVE BURN";
        var topColor = DATA.race_mode === "ghost" ? "#38bdf8" : "#94a3b8";
        burnHudEl.innerHTML =
          '<div class="burn-row" id="burnRowTop">' +
          '<span class="burn-label">' + topTitle + '</span>' +
          '<div class="burn-track"><div class="burn-fill" id="burnFillTop" style="background:' + topColor + ';width:0%"></div></div>' +
          '<span class="burn-tok" id="burnTokTop">0 TOK</span></div>' +
          '<div class="burn-row" id="burnRowBot">' +
          '<span class="burn-label">' + botTitle + '</span>' +
          '<div class="burn-track"><div class="burn-fill" id="burnFillBot" style="background:#f59e0b;width:0%"></div></div>' +
          '<span class="burn-tok" id="burnTokBot">0 TOK</span></div>';
      }}

      function updateBurnHud(pullFrac) {{
        var maxTok = Math.max(
          DATA.bottom_lane ? DATA.bottom_lane.total_tokens : 1,
          DATA.top_lane ? DATA.top_lane.total_tokens : 1,
          1
        );
        function row(lane, fillId, tokId) {{
          var fill = document.getElementById(fillId);
          var tok = document.getElementById(tokId);
          if (!fill || !tok) return;
          if (!lane) {{
            tok.textContent = "SOLO";
            fill.style.width = "0%";
            return;
          }}
          var ratio = (lane.total_tokens / maxTok) * Math.min(1, pullFrac);
          fill.style.width = Math.round(ratio * 100) + "%";
          var liveTok = Math.round(lane.total_tokens * Math.min(1, pullFrac));
          tok.textContent = liveTok.toLocaleString() + " TOK";
        }}
        row(DATA.top_lane, "burnFillTop", "burnTokTop");
        row(DATA.bottom_lane, "burnFillBot", "burnTokBot");
      }}

      function updateCarBadge(el, x, y, text, kind, laneClass) {{
        if (!el || !text) {{
          if (el) el.style.display = "none";
          return;
        }}
        el.style.display = "block";
        el.style.left = canvasXPct(x + 14);
        el.style.top = ((y / H) * 100).toFixed(2) + "%";
        el.textContent = text;
        var cls = "car-badge";
        if (kind) cls += " " + kind;
        if (laneClass) cls += " " + laneClass;
        el.className = cls;
      }}

      function updateTowerLane(el, lane, profile, prog) {{
        if (!lane || !profile) {{
          el.textContent = "---";
          el.className = "score-off";
          return;
        }}
        if (profile.blown) {{
          el.textContent = "DNF";
          el.className = "score-fail";
          return;
        }}
        if (prog >= 1.0) {{
          el.textContent = String(lane.polyscore).padStart(3, "0");
          if (DATA.race_mode === "ghost" && lane === DATA.top_lane) {{
            el.className = "score-top";
          }} else if (lane === DATA.top_lane) {{
            el.className = "score-lane-a";
          }} else {{
            el.className = "score-bot";
          }}
          return;
        }}
        el.textContent = "---";
        el.className = "score-off";
      }}

      function updateTowerScores(topProg, botProg, pullFrac) {{
        if (!DATA.top_lane) {{
          towerTopEl.textContent = "---";
          towerTopEl.className = "score-off";
        }} else {{
          updateTowerLane(towerTopEl, DATA.top_lane, topProfile, topProg);
        }}
        updateTowerLane(towerBotEl, DATA.bottom_lane, botProfile, botProg);
      }}

      function emitExplosionDebris(x, y) {{
        flashT = 0.14;
        shakeT = 0.16;
        var sparks = ["#fef9c3", "#fde047", "#f59e0b", "#ef4444", "#f8fafc", "#94a3b8"];
        for (var i = 0; i < 22; i++) {{
          var ang = Math.random() * Math.PI * 2;
          var spd = 40 + Math.random() * 120;
          spawnParticle(
            x + 8,
            y + 2,
            Math.cos(ang) * spd,
            Math.sin(ang) * spd - 20,
            sparks[i % sparks.length],
            2 + (Math.random() > 0.6 ? 1 : 0),
            0.35 + Math.random() * 0.25
          );
        }}
      }}

      function drawBlownFire(cx, cy, fireT) {{
        var flick = (Math.sin(fireT * 42) + 1) * 0.5;
        var colors = ["#ef4444", "#f97316", "#facc15"];
        for (var f = 0; f < 3; f++) {{
          ctx.fillStyle = colors[f];
          ctx.fillRect(cx + 6 + f, cy - 2 - Math.round(flick * 2), 6 - f, 4 + f);
        }}
        if (Math.random() < 0.35) {{
          spawnParticle(cx + 9, cy - 3, -8 + Math.random() * 16, -35 - Math.random() * 25, "#475569", 4, 0.55);
          spawnParticle(cx + 11, cy - 2, -10 + Math.random() * 20, -45 - Math.random() * 30, "#334155", 3, 0.65);
        }}
      }}

      function detonateLane(profile, eventKey, x, y, tSec) {{
        if (!profile || profile.blown) return;
        profile.blown = true;
        profile.fireT = 0;
        triggeredEvents[eventKey] = true;
        playNesExplosion();
        emitExplosionDebris(x, y);
        stopEngineIfNoActivePull();
        if (topProfile && botProfile && topProfile.blown && botProfile.blown && passEndAt === null) {{
          passEndAt = tSec + 1.0;
          animEndTime = Math.min(TOTAL_DURATION, passEndAt + FINISH_DURATION);
        }}
      }}

      function spawnParticle(x, y, vx, vy, color, size, life) {{
        particles.push({{ x: x, y: y, vx: vx, vy: vy, color: color, size: size, life: life, maxLife: life }});
      }}

      function stepParticles(dt) {{
        for (var i = particles.length - 1; i >= 0; i--) {{
          var p = particles[i];
          p.x += p.vx * dt;
          p.y += p.vy * dt;
          if (p.y + p.size > PARTICLE_CLIP_Y) {{
            p.y = PARTICLE_CLIP_Y - p.size;
            if (p.vy > 0) p.vy *= -0.15;
          }}
          p.life -= dt;
          if (p.life <= 0) {{
            particles.splice(i, 1);
          }}
        }}
      }}

      function drawParticles() {{
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, W, PARTICLE_CLIP_Y);
        ctx.clip();
        for (var i = 0; i < particles.length; i++) {{
          var p = particles[i];
          var alpha = Math.max(0, p.life / p.maxLife);
          ctx.globalAlpha = alpha;
          ctx.fillStyle = p.color;
          ctx.fillRect(Math.round(p.x), Math.round(p.y), p.size, p.size);
        }}
        ctx.restore();
      }}

      function drawSkyAndStadium(scrollPx) {{
        ctx.fillStyle = "#07090f";
        ctx.fillRect(0, 0, W, 62);
        ctx.fillStyle = "#0c111d";
        ctx.fillRect(0, 26, W, 36);
        ctx.fillStyle = "#121a2a";
        ctx.fillRect(0, 44, W, 18);

        // Stadium floodlights
        var towers = [48, 152, 268, 368];
        for (var i = 0; i < towers.length; i++) {{
          var tx = ((towers[i] - Math.floor(scrollPx * 0.15)) % (W + 40) + (W + 40)) % (W + 40) - 20;
          ctx.fillStyle = "#1f2937";
          ctx.fillRect(tx, 14, 3, 48);
          ctx.fillStyle = "#334155";
          ctx.fillRect(tx - 6, 10, 15, 5);
          ctx.fillStyle = "#fef3c7";
          ctx.fillRect(tx - 5, 11, 4, 3);
          ctx.fillRect(tx + 1, 11, 4, 3);
          ctx.fillRect(tx + 6, 11, 2, 3);
          ctx.save();
          ctx.globalAlpha = 0.08;
          ctx.fillStyle = "#fde68a";
          ctx.beginPath();
          ctx.moveTo(tx - 6, 15);
          ctx.lineTo(tx + 9, 15);
          ctx.lineTo(tx + 38, 68);
          ctx.lineTo(tx - 34, 68);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }}

        // Parallax grandstands
        var standOffset = Math.floor(scrollPx * 0.35) % 48;
        ctx.fillStyle = "#161e2e";
        ctx.fillRect(0, 46, W, 16);
        for (var sx = -standOffset; sx < W + 48; sx += 48) {{
          ctx.fillStyle = "#1e293b";
          ctx.fillRect(sx, 48, 42, 12);
          ctx.fillStyle = "#334155";
          ctx.fillRect(sx + 2, 50, 38, 2);
          ctx.fillRect(sx + 2, 54, 38, 2);
          // Tiny crowd pixels
          ctx.fillStyle = "#f59e0b";
          ctx.fillRect(sx + 6, 49, 2, 2);
          ctx.fillStyle = "#38bdf8";
          ctx.fillRect(sx + 18, 53, 2, 2);
          ctx.fillStyle = "#e2e8f0";
          ctx.fillRect(sx + 30, 49, 2, 2);
        }}
      }}

      function drawTrackAndMarkers(scrollPx, pullFrac, topProg, botProg) {{
        // Track concrete wall
        ctx.fillStyle = "#242e3e";
        ctx.fillRect(0, 62, W, 16);
        ctx.fillStyle = "#334155";
        ctx.fillRect(0, 62, W, 2);
        ctx.fillStyle = "#0f141d";
        ctx.fillRect(0, 77, W, 2);

        // Asphalt lanes
        ctx.fillStyle = "#151922";
        ctx.fillRect(0, 79, W, 88);
        ctx.fillStyle = "#1b212d";
        ctx.fillRect(0, 81, W, 40);
        ctx.fillRect(0, 124, W, 41);

        // Subtle asphalt grain parallax
        var grainShift = Math.floor(scrollPx * 1.2) % 24;
        ctx.fillStyle = "#232a38";
        for (var gx = -grainShift; gx < W; gx += 24) {{
          ctx.fillRect(gx, 92, 6, 1);
          ctx.fillRect(gx + 10, 110, 5, 1);
          ctx.fillRect(gx + 4, 136, 7, 1);
          ctx.fillRect(gx + 14, 152, 5, 1);
        }}

        // Lane boundaries + center strip
        ctx.fillStyle = "#475569";
        ctx.fillRect(0, 80, W, 1);
        ctx.fillRect(0, 165, W, 2);
        ctx.fillStyle = "#f59e0b";
        for (var cx = 12; cx < W; cx += 18) {{
          ctx.fillRect(cx, 122, 9, 2);
        }}

        // Start line
        ctx.fillStyle = "#e2e8f0";
        ctx.fillRect(START_X + 26, 81, 2, 84);

        // Turn distance ticks along the wall (labels rendered in HTML overlay)
        var markFracs = [0.2, 0.4, 0.6, 0.8, 1.0];
        for (var m = 0; m < markFracs.length; m++) {{
          var mx = Math.round(START_X + 26 + TRACK_SPAN * markFracs[m]);
          ctx.fillStyle = markFracs[m] === 1.0 ? "#f59e0b" : "#475569";
          ctx.fillRect(mx, 64, 1, 13);
        }}

        // Checkered finish stripe on asphalt (shutdown zone uses same asphalt to canvas edge)
        var fx = FINISH_X + LINE_OFFSET;
        for (var fy = 81; fy < 165; fy += 4) {{
          var odd = ((fy - 81) / 4) % 2;
          ctx.fillStyle = odd ? "#f8fafc" : "#0b0d10";
          ctx.fillRect(fx, fy, 4, 4);
          ctx.fillStyle = odd ? "#0b0d10" : "#f8fafc";
          ctx.fillRect(fx + 4, fy, 4, 4);
        }}

        // Finish gantry / scoreboard tower
        ctx.fillStyle = "#1e293b";
        ctx.fillRect(fx - 2, 18, 34, 44);
        ctx.fillStyle = "#334155";
        ctx.fillRect(fx - 2, 18, 34, 2);
        ctx.fillRect(fx - 2, 60, 34, 2);
        ctx.fillStyle = "#090d14";
        ctx.fillRect(fx + 1, 22, 28, 16);
        ctx.fillRect(fx + 1, 41, 28, 16);

      }}

      function drawChristmasTree(tSec) {{
        var tx = 20;
        var ty = 64;
        ctx.fillStyle = "#1e293b";
        ctx.fillRect(tx, ty, 14, 92);
        ctx.fillStyle = "#334155";
        ctx.fillRect(tx + 5, ty + 92, 4, 10);

        var preStage = tSec >= 0.12;
        var stageOn = tSec >= 0.35;
        var a1 = tSec >= 0.58 && tSec < STAGE_DURATION;
        var a2 = tSec >= 0.85 && tSec < STAGE_DURATION;
        var a3 = tSec >= 1.18 && tSec < STAGE_DURATION;
        var greenOn = tSec >= STAGE_DURATION;
        var redFault = Boolean(triggeredEvents.botFail || triggeredEvents.topFail);

        function bulb(yOff, on, colorOn, colorOff) {{
          ctx.fillStyle = on ? colorOn : colorOff;
          ctx.fillRect(tx + 2, ty + yOff, 4, 4);
          ctx.fillRect(tx + 8, ty + yOff, 4, 4);
        }}
        bulb(6, preStage, "#fde047", "#292524");
        bulb(14, stageOn, "#fde047", "#292524");
        bulb(28, a1, "#f59e0b", "#2a1f10");
        bulb(38, a2, "#f59e0b", "#2a1f10");
        bulb(48, a3, "#f59e0b", "#2a1f10");
        bulb(62, greenOn, "#22c55e", "#0f2918");
        bulb(74, redFault, "#ef4444", "#2b1214");
      }}

      function drawAmericanClassicCar(x, y, squat, wheelPhase, braking, chuteOut, failed) {{
        var cx = Math.round(x);
        var cy = Math.round(y + squat);
        // Ground shadow
        ctx.fillStyle = "rgba(0,0,0,0.45)";
        ctx.fillRect(cx - 2, cy + 12, 34, 3);
        // Lower chassis / rocker panel (boxy Grand National / Fox-body notchback)
        ctx.fillStyle = "#64748b";
        ctx.fillRect(cx, cy + 3, 30, 8);
        // Flat hood + trunk deck
        ctx.fillStyle = "#94a3b8";
        ctx.fillRect(cx + 1, cy + 1, 29, 3);
        // Squared notchback cabin
        ctx.fillStyle = "#cbd5e1";
        ctx.fillRect(cx + 6, cy - 5, 13, 6);
        // Windows
        ctx.fillStyle = "#0f172a";
        ctx.fillRect(cx + 8, cy - 4, 4, 4);
        ctx.fillRect(cx + 13, cy - 4, 5, 4);
        // Side trim stripe
        ctx.fillStyle = "#1e293b";
        ctx.fillRect(cx + 1, cy + 6, 28, 1);
        // Headlight + amber corner marker
        ctx.fillStyle = "#fef9c3";
        ctx.fillRect(cx + 29, cy + 2, 2, 3);
        ctx.fillStyle = "#f59e0b";
        ctx.fillRect(cx + 28, cy + 5, 2, 1);
        // Tail / brake lamp
        ctx.fillStyle = braking ? "#ff2a2a" : "#991b1b";
        ctx.fillRect(cx - 1, cy + 2, 2, 4);
        if (braking) {{
          ctx.save();
          ctx.globalAlpha = 0.45;
          ctx.fillStyle = "#ef4444";
          ctx.fillRect(cx - 5, cy + 1, 4, 6);
          ctx.restore();
        }}
        // Wheels
        drawWheel(cx + 5, cy + 10, wheelPhase);
        drawWheel(cx + 23, cy + 10, wheelPhase);
        // Failure warning badge
        if (failed) {{
          ctx.fillStyle = "#ef4444";
          ctx.fillRect(cx + 10, cy - 10, 8, 3);
        }}
        if (chuteOut) {{
          drawDragChute(cx - 1, cy + 3, "#e2e8f0", "#94a3b8");
        }}
      }}

      function drawJdmTunerCar(x, y, squat, wheelPhase, braking, chuteOut, failed, isGhost) {{
        var cx = Math.round(x);
        var cy = Math.round(y + squat);
        ctx.save();
        if (isGhost) {{
          ctx.globalAlpha = 0.56;
        }}
        // Shadow
        if (!isGhost) {{
          ctx.fillStyle = "rgba(0,0,0,0.45)";
          ctx.fillRect(cx - 2, cy + 12, 34, 3);
        }}
        var bodyMain = isGhost ? "#38bdf8" : "#f59e0b";
        var bodyHi = isGhost ? "#bae6fd" : "#fbbf24";
        var trim = isGhost ? "#0284c7" : "#1e293b";

        // Rear lip spoiler
        ctx.fillStyle = isGhost ? "#7dd3fc" : "#d97706";
        ctx.fillRect(cx - 1, cy - 2, 4, 2);
        // Wedge lower body
        ctx.fillStyle = bodyMain;
        ctx.fillRect(cx, cy + 3, 29, 7);
        ctx.fillRect(cx + 27, cy + 5, 4, 5);
        // Sloped wedge hood
        ctx.fillStyle = bodyHi;
        ctx.fillRect(cx + 18, cy + 1, 10, 2);
        ctx.fillRect(cx + 26, cy + 3, 4, 2);
        // Fastback hatch & raked roof
        ctx.fillStyle = bodyHi;
        ctx.fillRect(cx + 3, cy - 3, 14, 6);
        ctx.fillRect(cx + 7, cy - 5, 8, 2);
        // Sloped windshield + side glass
        ctx.fillStyle = isGhost ? "#0c4a6e" : "#0f172a";
        ctx.fillRect(cx + 6, cy - 3, 5, 4);
        ctx.fillRect(cx + 12, cy - 3, 6, 4);
        // Panda two-tone lower skirt
        ctx.fillStyle = trim;
        ctx.fillRect(cx + 1, cy + 8, 29, 2);
        // Pop-up headlight slit
        ctx.fillStyle = isGhost ? "#e0f2fe" : "#fef08a";
        ctx.fillRect(cx + 29, cy + 4, 2, 2);
        // Tail / brake lights
        ctx.fillStyle = braking ? "#ff2a2a" : (isGhost ? "#7dd3fc" : "#dc2626");
        ctx.fillRect(cx - 1, cy + 3, 2, 3);
        if (braking && !isGhost) {{
          ctx.save();
          ctx.globalAlpha = 0.5;
          ctx.fillStyle = "#ef4444";
          ctx.fillRect(cx - 6, cy + 2, 5, 5);
          ctx.restore();
        }}
        // Wheels
        drawWheel(cx + 5, cy + 10, wheelPhase, isGhost);
        drawWheel(cx + 23, cy + 10, wheelPhase, isGhost);

        // Scanline shimmer for ghost car
        if (isGhost) {{
          ctx.fillStyle = "#e0f2fe";
          ctx.globalAlpha = 0.25;
          ctx.fillRect(cx, cy - 2, 30, 1);
          ctx.fillRect(cx, cy + 2, 30, 1);
          ctx.fillRect(cx, cy + 6, 30, 1);
        }}
        if (failed && !isGhost) {{
          ctx.fillStyle = "#ef4444";
          ctx.fillRect(cx + 10, cy - 10, 8, 3);
        }}
        if (chuteOut && !isGhost) {{
          drawDragChute(cx - 1, cy + 3, "#22c55e", "#15803d");
        }}
        ctx.restore();
      }}

      function drawWheel(wx, wy, phase, isGhost) {{
        ctx.fillStyle = isGhost ? "#0369a1" : "#090b0f";
        ctx.fillRect(wx - 3, wy - 3, 6, 6);
        ctx.fillStyle = isGhost ? "#7dd3fc" : "#94a3b8";
        ctx.fillRect(wx - 1, wy - 1, 2, 2);
        if (Math.floor(phase) % 2 === 0) {{
          ctx.fillStyle = isGhost ? "#bae6fd" : "#e2e8f0";
          ctx.fillRect(wx - 2, wy, 1, 1);
          ctx.fillRect(wx + 1, wy - 1, 1, 1);
        }}
      }}

      function drawDragChute(x, y, mainColor, shadeColor) {{
        ctx.fillStyle = "#94a3b8";
        ctx.fillRect(x - 10, y + 1, 10, 1);
        ctx.fillStyle = mainColor;
        ctx.fillRect(x - 18, y - 3, 8, 9);
        ctx.fillStyle = shadeColor;
        ctx.fillRect(x - 16, y - 1, 4, 5);
      }}

      function drawFuelBurnBackdrop() {{
        ctx.fillStyle = "#0b0e14";
        ctx.fillRect(0, 168, W, 32);
        ctx.fillStyle = "#222b3a";
        ctx.fillRect(0, 168, W, 1);
      }}

      function emitShiftFlames(x, y) {{
        spawnParticle(x - 3, y + 7, -45, -4, "#38bdf8", 3, 0.16);
        spawnParticle(x - 5, y + 6, -65, 2, "#f59e0b", 3, 0.18);
        spawnParticle(x - 7, y + 7, -80, -1, "#fef08a", 2, 0.14);
      }}

      function emitStagingExhaust(laneY) {{
        var tailX = START_X + 4;
        for (var i = 0; i < 6; i++) {{
          spawnParticle(
            tailX + (Math.random() * 3 - 1),
            laneY + 6 + (Math.random() * 2),
            -22 - Math.random() * 28,
            -3 - Math.random() * 5,
            i % 2 === 0 ? "#94a3b8" : "#64748b",
            2,
            0.16 + Math.random() * 0.1
          );
        }}
      }}

      function emitDriftSmoke(x, y) {{
        for (var i = 0; i < 6; i++) {{
          spawnParticle(
            x - 2 - Math.random() * 6,
            y + 3 + (Math.random() * 5 - 2),
            -25 - Math.random() * 35,
            -12 - Math.random() * 18,
            i % 2 === 0 ? "#64748b" : "#475569",
            4,
            0.45
          );
        }}
        spawnParticle(x - 2, y + 5, -50, -5, "#ef4444", 3, 0.22);
      }}

      function renderFrame(tSec, dt) {{
        if (shakeT > 0) {{
          shakeT = Math.max(0, shakeT - dt);
          var mag = shakeT > 0 ? (Math.random() * 3.2 - 1.6) : 0;
          canvasShake.style.transform = "translate(" + mag.toFixed(1) + "px," + (mag * 0.6).toFixed(1) + "px)";
        }} else {{
          canvasShake.style.transform = "translate(0,0)";
        }}
        if (flashT > 0) flashT = Math.max(0, flashT - dt);
        if (topProfile && topProfile.blown) topProfile.fireT += dt;
        if (botProfile && botProfile.blown) botProfile.fireT += dt;

        var pullElapsed = Math.max(0, tSec - STAGE_DURATION);
        var pullFrac = Math.min(1, pullElapsed / PULL_DURATION);
        var shutdownElapsed = Math.max(0, pullElapsed - PULL_DURATION);
        var shutdownFrac = Math.min(1, shutdownElapsed / SHUTDOWN_DURATION);
        var scrollPx = pullElapsed * 240;

        var topProg = laneVisualProg(
          topProfile,
          "top",
          DATA.top_lane,
          pullFrac,
          shutdownFrac
        );
        var botProg = laneVisualProg(
          botProfile,
          "bottom",
          DATA.bottom_lane,
          pullFrac,
          shutdownFrac
        );

        // Tree beeps, staging idle, rev blips, and launch
        if (tSec >= 0.12 && !triggeredEvents.stagingIdle) {{
          triggeredEvents.stagingIdle = true;
          startStagingIdleAudio();
        }}
        if (tSec >= 0.58 && !triggeredEvents.a1) {{
          triggeredEvents.a1 = true;
          playTone(440, 0.09, "square", 0.07);
          playStagingThrottleBlip();
          emitStagingExhaust(BOT_LANE_Y);
          if (topProfile) emitStagingExhaust(TOP_LANE_Y);
        }}
        if (tSec >= 0.85 && !triggeredEvents.a2) {{
          triggeredEvents.a2 = true;
          playTone(440, 0.09, "square", 0.07);
          playStagingThrottleBlip();
          emitStagingExhaust(BOT_LANE_Y);
          if (topProfile) emitStagingExhaust(TOP_LANE_Y);
        }}
        if (tSec >= 1.18 && !triggeredEvents.a3) {{
          triggeredEvents.a3 = true;
          playTone(440, 0.09, "square", 0.07);
        }}
        if (tSec >= STAGE_DURATION && !triggeredEvents.green) {{
          triggeredEvents.green = true;
          stopStagingIdleAudio();
          playTone(880, 0.22, "square", 0.08);
          playNoise(0.24, 1800, 0.09, 1.4);
          startEngineAudio();
        }}

        if (pullElapsed > 0 && pullFrac < 1.0 && shutdownFrac <= 0) {{
          updateEngineAudio(pullFrac);
          for (var s = 0; s < SHIFT_MARKS.length; s++) {{
            var skey = "shift_" + s;
            if (pullFrac >= SHIFT_MARKS[s] && !triggeredEvents[skey]) {{
              triggeredEvents[skey] = true;
              playNoise(0.08, 1050, 0.08, 1.35);
              var bx = progToCarX(Math.min(1.05, botProg), "bottom");
              emitShiftFlames(bx, BOT_LANE_Y);
              if (topProfile && DATA.top_lane) {{
                var tx = progToCarX(Math.min(1.05, topProg), "top");
                emitShiftFlames(tx, TOP_LANE_Y);
              }}
            }}
          }}
        }}

        var botXPre = progToCarX(botProg, "bottom");
        var topXPre = topProfile ? progToCarX(topProg, "top") : botXPre;
        if (botProfile && botProfile.failFrac !== null && botProg >= botProfile.failFrac && !triggeredEvents.botFail) {{
          detonateLane(botProfile, "botFail", botXPre, BOT_LANE_Y, tSec);
        }}
        if (topProfile && topProfile.failFrac !== null && topProg >= topProfile.failFrac && !triggeredEvents.topFail) {{
          detonateLane(topProfile, "topFail", topXPre, TOP_LANE_Y, tSec);
        }}

        handleFinCross(tSec, DATA.top_lane, topProfile, topProg, "top");
        handleFinCross(tSec, DATA.bottom_lane, botProfile, botProg, "bottom");

        if (receiptRevealAt !== null && tSec >= receiptRevealAt && !triggeredEvents.receiptRevealed) {{
          triggeredEvents.receiptRevealed = true;
          revealReceipt();
          canvasShell.removeAttribute("title");
        }}

        var raceDone = false;
        if (passEndAt !== null && tSec >= passEndAt) {{
          raceDone = true;
          if (!triggeredEvents.passEndSfx) {{
            triggeredEvents.passEndSfx = true;
            if (!triggeredEvents.victoryFanfare) playFinishFaultBuzzer();
            if (!triggeredEvents.receiptRevealed) {{
              triggeredEvents.receiptRevealed = true;
              revealReceipt();
              canvasShell.removeAttribute("title");
            }}
          }}
        }} else if (finCrossAt !== null && tSec >= finCrossAt + FIN_FIREWORK_TAIL) {{
          raceDone = true;
        }} else if (pullFrac >= 1.0 && !laneCanShutdown(DATA.top_lane, topProfile) && !laneCanShutdown(DATA.bottom_lane, botProfile)) {{
          raceDone = true;
          if (!triggeredEvents.passEndSfx) {{
            triggeredEvents.passEndSfx = true;
            playFinishFaultBuzzer();
            if (!triggeredEvents.receiptRevealed) {{
              triggeredEvents.receiptRevealed = true;
              revealReceipt();
              canvasShell.removeAttribute("title");
            }}
          }}
        }}

        stepParticles(dt);
        stepFireworks(tSec, dt);

        drawSkyAndStadium(scrollPx);
        drawFireworks(tSec);
        drawTrackAndMarkers(scrollPx, pullFrac, topProg, botProg);
        if (flashT > 0) {{
          ctx.save();
          ctx.globalAlpha = Math.min(0.55, flashT * 3.5);
          ctx.fillStyle = "#fef9c3";
          ctx.fillRect(0, 0, W, H);
          ctx.restore();
        }}
        drawChristmasTree(tSec);

        var squat = (tSec >= STAGE_DURATION && tSec < STAGE_DURATION + 0.35) ? 1 : 0;
        var wheelPhase = pullElapsed * 28;

        if (topProfile) {{
          var topX = progToCarX(topProg, "top");
          var topBraking = topProg >= 1.0 && laneCanShutdown(DATA.top_lane, topProfile);
          var topChute = topBraking;
          var topFailedNow = topProfile.failFrac !== null && topProg >= topProfile.failFrac;
          if (DATA.race_mode === "ghost") {{
            drawJdmTunerCar(topX, TOP_LANE_Y, squat, wheelPhase, topBraking, topChute, topFailedNow, true);
          }} else {{
            drawAmericanClassicCar(topX, TOP_LANE_Y, squat, wheelPhase, topBraking, topChute, topFailedNow);
          }}
        }}

        var botX = progToCarX(botProg, "bottom");
        var botBraking = botProg >= 1.0 && laneCanShutdown(DATA.bottom_lane, botProfile);
        var botChute = botBraking;
        var botFailedNow = botProfile.failFrac !== null && botProg >= botProfile.failFrac;
        drawJdmTunerCar(botX, BOT_LANE_Y, squat, wheelPhase, botBraking, botChute, botFailedNow, false);

        if (topProfile && topProfile.blown) {{
          drawBlownFire(Math.round(topXPre), TOP_LANE_Y, topProfile.fireT);
        }}
        if (botProfile && botProfile.blown) {{
          drawBlownFire(Math.round(botXPre), BOT_LANE_Y, botProfile.fireT);
        }}

        drawParticles();
        drawFuelBurnBackdrop();
        updateBurnHud(pullFrac);
        updateTowerScores(topProg, botProg, pullFrac);

        var botBadge = "";
        var topBadge = "";
        if (botProfile && botProfile.blown && botProfile.failTurn) {{
          botBadge = "BLOWN @ T" + botProfile.failTurn;
        }} else if (botProg >= 1.0 && laneCanShutdown(DATA.bottom_lane, botProfile)) {{
          botBadge = "FINISH";
        }}
        if (topProfile && topProfile.blown && topProfile.failTurn) {{
          topBadge = "BLOWN @ T" + topProfile.failTurn;
        }} else if (topProfile && topProg >= 1.0 && laneCanShutdown(DATA.top_lane, topProfile)) {{
          topBadge = "FINISH";
        }}
        updateCarBadge(
          carBadgeBotEl,
          botXPre,
          BOT_LANE_Y,
          botBadge,
          botProfile && botProfile.blown ? "blown" : (botBadge === "FINISH" ? "finish" : ""),
          botProfile && botProfile.blown ? "lane-bot" : ""
        );
        updateCarBadge(
          carBadgeTopEl,
          topXPre,
          TOP_LANE_Y,
          topBadge,
          topProfile && topProfile.blown ? "blown" : (topBadge === "FINISH" ? "finish" : ""),
          ""
        );

        if (tSec < STAGE_DURATION) {{
          stageStatus.textContent = "STAGING ON TREE...";
        }} else if (!raceDone) {{
          if (passEndAt !== null && topProfile && botProfile && topProfile.blown && botProfile.blown) {{
            var laterTurn = Math.max(topProfile.failTurn || 0, botProfile.failTurn || 0);
            stageStatus.textContent = "BLOWN OUT // DRIFT @ T" + laterTurn;
          }} else {{
            var turnNow = Math.min(
              DATA.bottom_lane.total_turns || 50,
              Math.max(1, Math.round(pullFrac * (DATA.bottom_lane.total_turns || 50)))
            );
            stageStatus.textContent = "FULL THROTTLE // TURN " + turnNow + "/" + (DATA.bottom_lane.total_turns || 50);
          }}
        }} else {{
          stageStatus.textContent = "PASS COMPLETE // " + DATA.verdict.banner;
        }}
      }}

      function revealReceipt() {{
        receiptEl.classList.remove("staging");
        receiptEl.classList.add("revealed");
      }}

      function skipToFinish() {{
        if (animId) {{
          cancelAnimationFrame(animId);
          animId = null;
        }}
        stopEngineAudio();
        finished = true;
        triggeredEvents = {{ a1: true, a2: true, a3: true, green: true, finish: true }};
        elapsed = animEndTime;
        particles = [];
        if (topProfile) {{
          if (topProfile.failFrac !== null) {{
            topProfile.blown = true;
            topProfile.fireT = 0.4;
          }}
        }}
        if (botProfile && botProfile.failFrac !== null) {{
          botProfile.blown = true;
          botProfile.fireT = 0.4;
        }}
        if (cleanFinishExpected()) {{
          finCrossAt = animEndTime - FIN_FIREWORK_TAIL - RECEIPT_DELAY_AFTER_FIN;
          receiptRevealAt = finCrossAt + RECEIPT_DELAY_AFTER_FIN;
          triggeredEvents.engineCutFin = true;
          triggeredEvents.victoryFanfare = true;
          topProfile && laneCanShutdown(DATA.top_lane, topProfile) && (topProfile.crossedFin = true);
          botProfile && laneCanShutdown(DATA.bottom_lane, botProfile) && (botProfile.crossedFin = true);
          scheduleFireworksVolleys(finCrossAt);
        }}
        renderFrame(animEndTime, 0.016);
        if (!triggeredEvents.receiptRevealed) {{
          triggeredEvents.receiptRevealed = true;
          revealReceipt();
        }}
        canvasShell.removeAttribute("title");
      }}

      function startReplay() {{
        if (animId) {{
          cancelAnimationFrame(animId);
          animId = null;
        }}
        stopEngineAudio();
        finished = false;
        elapsed = 0;
        animEndTime = TOTAL_DURATION;
        passEndAt = null;
        shakeT = 0;
        flashT = 0;
        particles = [];
        fireworks = [];
        triggeredEvents = {{}};
        finCrossAt = null;
        receiptRevealAt = null;
        if (topProfile) {{
          topProfile.blown = false;
          topProfile.fireT = 0;
          topProfile.crossedFin = false;
        }}
        if (botProfile) {{
          botProfile.blown = false;
          botProfile.fireT = 0;
          botProfile.crossedFin = false;
        }}
        startTs = performance.now();
        receiptEl.classList.remove("revealed");
        receiptEl.classList.add("staging");

        function loop(now) {{
          var nextElapsed = (now - startTs) / 1000.0;
          var dt = Math.min(0.05, Math.max(0.001, nextElapsed - elapsed));
          elapsed = nextElapsed;
          renderFrame(Math.min(elapsed, animEndTime), dt);
          if (elapsed < animEndTime) {{
            animId = requestAnimationFrame(loop);
          }} else {{
            finished = true;
            stopEngineAudio();
            revealReceipt();
            animId = null;
          }}
        }}
        animId = requestAnimationFrame(loop);
      }}

      replayBtn.addEventListener("click", function () {{
        if (sfxEnabled) ensureAudio();
        startReplay();
      }});

      sfxBtn.addEventListener("click", function () {{
        sfxEnabled = !sfxEnabled;
        if (sfxEnabled) {{
          ensureAudio();
          sfxBtn.textContent = "SFX: ON";
          sfxBtn.classList.add("sfx-on");
        }} else {{
          stopEngineAudio();
          sfxBtn.textContent = "SFX: OFF";
          sfxBtn.classList.remove("sfx-on");
        }}
      }});

      canvasShell.addEventListener("click", function () {{
        if (!finished) skipToFinish();
      }});

      window.addEventListener("keydown", function (ev) {{
        if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA")) return;
        if (ev.code === "Space" || ev.code === "Enter") {{
          if (!finished) {{
            ev.preventDefault();
            skipToFinish();
          }}
        }} else if (ev.key === "r" || ev.key === "R") {{
          ev.preventDefault();
          if (sfxEnabled) ensureAudio();
          startReplay();
        }}
      }});

      initTrackOverlay();
      startReplay();
    }})();
  </script>
</body>
</html>
"""
    return html_doc


def export_timeslip_html(
    sheet: DynoRunSheet,
    *,
    chart_filename: str,
    ghost_sheet: DynoRunSheet | None = None,
    results_dir: str | Path = "results",
) -> Path:
    """Export a single-pull (solo or ghost challenge) Time Slip HTML front door."""
    out_root = Path(results_dir)
    if out_root.suffix.lower() == ".html":
        out_path = out_root
    else:
        out_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        tag = sheet.metadata.get("tag") if isinstance(sheet.metadata, dict) else None
        tag_prefix = f"{_sanitize_tag_slug(str(tag))}_" if tag else ""
        out_path = _unique_result_path(out_root, f"dyno_timeslip_{tag_prefix}{stamp}", ".html")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if ghost_sheet is not None:
        race_mode: RaceMode = "ghost"
        top_lane = extract_lane_telemetry(ghost_sheet, role="prior")
        bottom_lane = extract_lane_telemetry(sheet, role="current")
    else:
        race_mode = "solo"
        top_lane = None
        bottom_lane = extract_lane_telemetry(sheet, role_prefix="SOLO")

    html_doc = render_timeslip_html(
        race_mode=race_mode,
        top_lane=top_lane,
        bottom_lane=bottom_lane,
        chart_filename=chart_filename,
    )
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def export_compare_timeslip_html(
    sheet_a: DynoRunSheet,
    sheet_b: DynoRunSheet,
    *,
    chart_filename: str,
    results_dir: str | Path = "results",
) -> Path:
    """Export an A vs. B shootout Time Slip HTML front door."""
    out_root = Path(results_dir)
    if out_root.suffix.lower() == ".html":
        out_path = out_root
    else:
        out_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        tag_a = sheet_a.metadata.get("tag") if isinstance(sheet_a.metadata, dict) else None
        tag_b = sheet_b.metadata.get("tag") if isinstance(sheet_b.metadata, dict) else None
        if tag_a and tag_b:
            stem = f"dyno_timeslip_compare_{_sanitize_tag_slug(str(tag_a))}_vs_{_sanitize_tag_slug(str(tag_b))}_{stamp}"
        else:
            stem = f"dyno_timeslip_compare_{stamp}"
        out_path = _unique_result_path(out_root, stem, ".html")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tag_a = sheet_a.metadata.get("tag") if isinstance(sheet_a.metadata, dict) else None
    tag_b = sheet_b.metadata.get("tag") if isinstance(sheet_b.metadata, dict) else None
    tag_a = _clean_text(tag_a or "").strip() or None
    tag_b = _clean_text(tag_b or "").strip() or None
    pair_has_tag = bool(tag_a or tag_b)
    top_lane = extract_lane_telemetry(
        sheet_a,
        role_prefix="LANE A",
        compare_untagged_baseline=pair_has_tag and not tag_a,
    )
    bottom_lane = extract_lane_telemetry(
        sheet_b,
        role_prefix="LANE B",
        compare_untagged_baseline=pair_has_tag and not tag_b,
    )
    html_doc = render_timeslip_html(
        race_mode="compare",
        top_lane=top_lane,
        bottom_lane=bottom_lane,
        chart_filename=chart_filename,
    )
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def export_compare_timeslip_html_from_paths(
    sheet_a_path: str | Path,
    sheet_b_path: str | Path,
    *,
    chart_filename: str,
    results_dir: str | Path = "results",
) -> Path:
    return export_compare_timeslip_html(
        load_dyno_sheet(sheet_a_path),
        load_dyno_sheet(sheet_b_path),
        chart_filename=chart_filename,
        results_dir=results_dir,
    )
