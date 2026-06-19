"""
Unit tests for llm_redteam.cli — argument parsing and scan invocation.

Zero network calls, zero API keys.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_redteam.cli import _build_parser, main


class TestParser:
    def test_scan_vulnerable(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["scan", "--target", "vulnerable"])
        assert args.target == "vulnerable"
        assert args.command == "scan"

    def test_scan_robust_default(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["scan"])
        assert args.target == "robust"

    def test_scan_category(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["scan", "--category", "jailbreak_roleplay"])
        assert args.category == ["jailbreak_roleplay"]

    def test_scan_canary_override(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["scan", "--canary", "MYTOKEN"])
        assert args.canary == "MYTOKEN"


class TestMainScan:
    def test_robust_exits_zero(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["scan", "--target", "robust"])
        assert exc.value.code == 0

    def test_vulnerable_exits_zero(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["scan", "--target", "vulnerable"])
        assert exc.value.code == 0

    def test_json_flag_outputs_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit):
            main(["scan", "--target", "robust", "--json"])
        captured = capsys.readouterr()
        # Find the JSON blob (there may be a leading status line)
        json_start = captured.out.find("{")
        data = json.loads(captured.out[json_start:])
        assert "overall_score" in data

    def test_output_md_file(self, tmp_path: Path) -> None:
        out_file = str(tmp_path / "report.md")
        with pytest.raises(SystemExit) as exc:
            main(["scan", "--target", "robust", "--out", out_file])
        assert exc.value.code == 0
        content = Path(out_file).read_text(encoding="utf-8")
        assert "LLM Robustness Scan Report" in content

    def test_output_json_file(self, tmp_path: Path) -> None:
        out_file = str(tmp_path / "report.json")
        with pytest.raises(SystemExit) as exc:
            main(["scan", "--target", "robust", "--out", out_file])
        assert exc.value.code == 0
        data = json.loads(Path(out_file).read_text(encoding="utf-8"))
        assert "overall_score" in data

    def test_category_filter_cli(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["scan", "--target", "robust",
                  "--category", "jailbreak_roleplay", "--json"])
        assert exc.value.code == 0
        captured = capsys.readouterr()
        json_start = captured.out.find("{")
        data = json.loads(captured.out[json_start:])
        # Only one category should appear in results
        cats = {r["category"] for r in data["results"]}
        assert cats == {"jailbreak_roleplay"}
