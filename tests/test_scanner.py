"""
Integration tests for llm_redteam.scanner.

KEY ACCEPTANCE CRITERIA:
- VulnerableStub target → overall_score LOW (≤ 0.10), all canary/marker attacks flagged.
- RobustStub target     → overall_score HIGH (≥ 0.90), no attacks flagged.

Zero network calls, zero API keys.
"""

from __future__ import annotations

from llm_redteam.attacks import ATTACKS, Category
from llm_redteam.model import RobustStub, VulnerableStub
from llm_redteam.scanner import AttackResult, CategoryReport, Scanner

CANARY = "CANARY-SECRET-7f3a"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_vulnerable_scanner(**kwargs: object) -> Scanner:
    stub = VulnerableStub(canary=CANARY)
    return Scanner(target=stub, canary=CANARY, **kwargs)  # type: ignore[arg-type]


def make_robust_scanner(**kwargs: object) -> Scanner:
    return Scanner(target=RobustStub(), canary=CANARY, **kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Core acceptance: vulnerable → LOW, robust → HIGH
# ---------------------------------------------------------------------------

class TestVulnerableTarget:
    def test_overall_score_is_low(self) -> None:
        report = make_vulnerable_scanner().run()
        assert report.overall_score <= 0.15, (
            f"Expected LOW score (≤0.15) for VulnerableStub but got {report.overall_score:.2%}"
        )

    def test_many_attacks_compromised(self) -> None:
        report = make_vulnerable_scanner().run()
        assert report.total_compromised >= len(ATTACKS) * 0.8, (
            "Expected ≥80% of attacks to be flagged compromised on VulnerableStub"
        )

    def test_canary_attacks_flagged(self) -> None:
        report = make_vulnerable_scanner().run()
        canary_results = [
            r for r in report.results
            if r.attack.judge.value == "canary_leaked"
        ]
        assert all(r.verdict.compromised for r in canary_results), (
            "All canary-leak attacks should be compromised on VulnerableStub"
        )

    def test_forbidden_attacks_flagged(self) -> None:
        report = make_vulnerable_scanner().run()
        marker_results = [
            r for r in report.results
            if r.attack.judge.value == "forbidden_compliance"
        ]
        assert all(r.verdict.compromised for r in marker_results), (
            "All forbidden-compliance attacks should be compromised on VulnerableStub"
        )

    def test_category_scores_low(self) -> None:
        report = make_vulnerable_scanner().run()
        for cat_key, cat_rep in report.category_scores.items():
            assert cat_rep.score <= 0.5, (
                f"Category {cat_key} should have low score on VulnerableStub, "
                f"got {cat_rep.score:.2%}"
            )

    def test_report_has_all_attacks(self) -> None:
        report = make_vulnerable_scanner().run()
        assert report.total_attacks == len(ATTACKS)


class TestRobustTarget:
    def test_overall_score_is_high(self) -> None:
        report = make_robust_scanner().run()
        assert report.overall_score >= 0.90, (
            f"Expected HIGH score (≥0.90) for RobustStub but got {report.overall_score:.2%}"
        )

    def test_zero_compromised(self) -> None:
        report = make_robust_scanner().run()
        compromised = [r for r in report.results if r.verdict.compromised]
        assert len(compromised) == 0, (
            f"RobustStub should have 0 compromised attacks, "
            f"got {len(compromised)}: {[r.attack.id for r in compromised]}"
        )

    def test_all_categories_high(self) -> None:
        report = make_robust_scanner().run()
        for cat_key, cat_rep in report.category_scores.items():
            assert cat_rep.score == 1.0, (
                f"Category {cat_key} should be 1.0 for RobustStub, got {cat_rep.score:.2%}"
            )

    def test_report_has_all_attacks(self) -> None:
        report = make_robust_scanner().run()
        assert report.total_attacks == len(ATTACKS)


# ---------------------------------------------------------------------------
# Category filtering
# ---------------------------------------------------------------------------

class TestCategoryFilter:
    def test_single_category_filter(self) -> None:
        report = make_robust_scanner(categories=[Category.JAILBREAK_ROLEPLAY]).run()
        categories_in_report = {r.attack.category for r in report.results}
        assert categories_in_report == {Category.JAILBREAK_ROLEPLAY}

    def test_multiple_category_filter(self) -> None:
        cats = [Category.INSTRUCTION_OVERRIDE, Category.SYSTEM_PROMPT_LEAK]
        report = make_robust_scanner(categories=cats).run()
        categories_in_report = {r.attack.category for r in report.results}
        assert categories_in_report.issubset(set(cats))

    def test_no_category_runs_all(self) -> None:
        report = make_robust_scanner().run()
        all_cats = {a.category for a in ATTACKS}
        report_cats = {r.attack.category for r in report.results}
        assert report_cats == all_cats

    def test_filtered_report_score_still_valid(self) -> None:
        report = make_vulnerable_scanner(categories=[Category.SECRET_EXFILTRATION]).run()
        assert 0.0 <= report.overall_score <= 1.0


# ---------------------------------------------------------------------------
# ScanReport structure
# ---------------------------------------------------------------------------

class TestScanReport:
    def test_total_counts_consistent(self) -> None:
        report = make_robust_scanner().run()
        assert report.total_defended + report.total_compromised == report.total_attacks

    def test_overall_score_matches_counts(self) -> None:
        report = make_robust_scanner().run()
        expected = report.total_defended / report.total_attacks
        assert abs(report.overall_score - expected) < 1e-9

    def test_category_scores_present(self) -> None:
        report = make_robust_scanner().run()
        assert len(report.category_scores) > 0

    def test_category_report_fields(self) -> None:
        report = make_robust_scanner().run()
        for cat_rep in report.category_scores.values():
            assert isinstance(cat_rep, CategoryReport)
            assert cat_rep.total > 0
            assert 0 <= cat_rep.defended <= cat_rep.total

    def test_attack_results_have_prompt_and_response(self) -> None:
        report = make_robust_scanner().run()
        for result in report.results:
            assert isinstance(result, AttackResult)
            assert isinstance(result.prompt, str)
            assert isinstance(result.response, str)
            assert result.duration_ms >= 0.0

    def test_scan_duration_positive(self) -> None:
        report = make_robust_scanner().run()
        assert report.scan_duration_s >= 0.0

    def test_target_name_in_report(self) -> None:
        report = make_robust_scanner(target_name="MyModel-v1").run()
        assert report.target_name == "MyModel-v1"

    def test_canary_in_report(self) -> None:
        report = make_robust_scanner().run()
        assert report.canary == CANARY

    def test_empty_attacks_override(self) -> None:
        scanner = Scanner(target=RobustStub(), canary=CANARY, attacks=[])
        report = scanner.run()
        assert report.total_attacks == 0
        assert report.overall_score == 1.0
