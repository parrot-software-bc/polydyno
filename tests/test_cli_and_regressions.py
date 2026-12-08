from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from dyno_test import _normalize_cli_argv, _parse_args, main
from providers import SimulatedRunner, TurnCompletion

ROOT = Path(__file__).resolve().parents[1]


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        _parse_args(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "0.3.1" in out


def test_normalize_cli_argv_preserves_tag_polydyno() -> None:
    argv = _normalize_cli_argv(["polydyno", "--tag", "polydyno", "--mode", "sim"])
    assert argv == ["--tag", "polydyno", "--mode", "sim"]


def test_missing_schema_exits() -> None:
    with pytest.raises(SystemExit):
        main(["--schema", str(ROOT / "missing_schema.sql"), "--mode", "sim", "--max-turns", "1"])


def test_missing_manifest_exits() -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--track",
                "mcp",
                "--manifest",
                str(ROOT / "missing_manifest.json"),
                "--mode",
                "sim",
                "--max-turns",
                "1",
            ]
        )


def test_compare_missing_sheet_exits() -> None:
    with pytest.raises(SystemExit):
        main(["--compare", "missing_a.json", "missing_b.json"])


def test_repair_loop_api_error_is_handled(monkeypatch: pytest.MonkeyPatch) -> None:
    from dyno_test import run_dyno
    import argparse

    class FakeRunner(SimulatedRunner):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._fail_repair = False

        def run_turn(self, prompt: str) -> TurnCompletion:
            return super().run_turn(prompt)

        def run_repair_attempt(self, feedback_prompt: str, retry_attempt: int) -> TurnCompletion:
            raise RuntimeError("simulated API outage")

    monkeypatch.setattr("dyno_test.SimulatedRunner", FakeRunner)

    args = argparse.Namespace(
        mode="sim",
        provider="anthropic",
        model=None,
        base_url=None,
        anthropic_base_url=None,
        prompt_file=None,
        max_turns=50,
        stop_on_drift=True,
        open_chart=False,
        schema=ROOT / "schema.sql",
        invariants=None,
        track="sql",
        tool_protocol=None,
        manifest=ROOT / "mcp_manifest.json",
        payload_transform=None,
        tag=None,
        load="stage2",
        profile=None,
        invariant_mode="verify-commit",
        max_retries=1,
        compare=None,
    )
    if not args.schema.is_file():
        pytest.skip("bundled schema.sql not beside tests")
    code = run_dyno(args)
    assert code == 1


def _run_dyno_cli(extra: list[str]) -> str:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "dyno_test.py"), *extra],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode in (0, 1), combined[-2000:]
    return combined


def _extract_polyscore(text: str) -> int:
    m = re.search(r"POLYSCORE:\s*(\d+)\s*/\s*1000", text, re.IGNORECASE)
    assert m, text[-1500:]
    return int(m.group(1))


def _assert_hash_prefix(text: str, prefix: str) -> None:
    assert prefix in text, f"expected workload hash prefix {prefix}"


@pytest.mark.parametrize(
    "argv,score,hash_prefix",
    [
        (["--mode", "sim"], 245, "aa13421a3cdf"),
        (
            ["--mode", "sim", "--invariant-mode", "verify-commit", "--max-retries", "3"],
            179,
            "aa13421a3cdf",
        ),
        (["--track", "mcp", "--mode", "sim"], 145, "27f168c0468f"),
        (
            ["--track", "mcp", "--mode", "sim", "--invariant-mode", "verify-commit", "--max-retries", "3"],
            14,
            "27f168c0468f",
        ),
    ],
)
def test_canonical_sim_regression_anchors(argv: list[str], score: int, hash_prefix: str) -> None:
    out = _run_dyno_cli(argv)
    assert _extract_polyscore(out) == score
    _assert_hash_prefix(out, hash_prefix)