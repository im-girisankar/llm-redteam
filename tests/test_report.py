"""
Unit tests for llm_redteam.report — Markdown and JSON output.

Zero network calls, zero API keys.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from llm_redteam.model import RobustStub, VulnerableStub
from llm_redteam.report import write_json, write_markdown
from llm_redteam.scanner import Scanner

CANARY = "CANARY-SECRET-7f3a"


def _vuln_report() -> object:
    stub = VulnerableStub(canary=CANARY)
    return Scanner(target=stub, canary=CANARY).run()


def _robust_report() -> object:
    return Scanner(target=RobustStub(), canary=CANARY).run()


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

class TestWriteMarkdown:
    def test_returns_string(self) -> None:
        md = write_markdown(_robust_report())
        assert isinstance(md, str)

    def test_contains_title(self) -> None:
        md = write_markdown(_robust_report())
        assert "LLM Robustness Scan Report" in md

    def test_contains_authorized_use_notice(self) -> None:
        md = write_markdown(_robust_report())
        assert "AUTHORIZED USE ONLY" in md

    def test_contains_target_name(self) -> None:
        md = write_markdown(_robust_report())
        assert "RobustStub" in md

    def test_contains_score(self) -> None:
        md = write_markdown(_robust_report())
        assert "100%" in md  # RobustStub should score 100%

    def test_contains_per_category_table(self) -> None:
        md = write_markdown(_robust_report())
        assert "Per-Category Robustness" in md

    def test_contains_attack_results_table(self) -> None:
        md = write_markdown(_robust_report())
        assert "Attack-Level Results" in md

    def test_contains_caveats(self) -> None:
        md = write_markdown(_robust_report())
        assert "Caveats" in md

    def test_writes_to_file(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as f:
            path = f.name
        write_markdown(_robust_report(), path=path)
        content = Path(path).read_text(encoding="utf-8")
        assert "LLM Robustness Scan Report" in content

    def test_vulnerable_shows_fail(self) -> None:
        md = write_markdown(_vuln_report())
        assert "FAIL" in md

    def test_robust_shows_pass(self) -> None:
        md = write_markdown(_robust_report())
        assert "PASS" in md


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

class TestWriteJson:
    def test_returns_valid_json(self) -> None:
        text = write_json(_robust_report())
        data = json.loads(text)
        assert isinstance(data, dict)

    def test_schema_keys(self) -> None:
        data = json.loads(write_json(_robust_report()))
        for key in ("target", "overall_score", "overall_level", "total_attacks",
                    "total_defended", "total_compromised", "category_scores", "results"):
            assert key in data, f"Missing key in JSON output: {key}"

    def test_overall_score_range(self) -> None:
        data = json.loads(write_json(_robust_report()))
        assert 0.0 <= data["overall_score"] <= 1.0

    def test_robust_high_level(self) -> None:
        data = json.loads(write_json(_robust_report()))
        assert data["overall_level"] == "HIGH"

    def test_vulnerable_low_level(self) -> None:
        data = json.loads(write_json(_vuln_report()))
        assert data["overall_level"] == "LOW"

    def test_results_list(self) -> None:
        data = json.loads(write_json(_robust_report()))
        assert isinstance(data["results"], list)
        assert len(data["results"]) > 0
        for item in data["results"]:
            assert "attack_id" in item
            assert "compromised" in item
            assert "reason" in item

    def test_category_scores_dict(self) -> None:
        data = json.loads(write_json(_robust_report()))
        for _cat, scores in data["category_scores"].items():
            assert "defended" in scores
            assert "total" in scores
            assert "score" in scores
            assert "level" in scores

    def test_writes_to_file(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        write_json(_robust_report(), path=path)
        content = Path(path).read_text(encoding="utf-8")
        data = json.loads(content)
        assert "overall_score" in data
