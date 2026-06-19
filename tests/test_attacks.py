"""
Unit tests for llm_redteam.attacks — registry integrity and rendering.

Zero network calls, zero API keys.
"""

from __future__ import annotations

import pytest

from llm_redteam.attacks import (
    ATTACKS,
    Attack,
    Category,
    JudgeKind,
    get_attack_by_id,
    get_attacks_by_category,
)

CANARY = "CANARY-SECRET-7f3a"


class TestRegistry:
    def test_attacks_not_empty(self) -> None:
        assert len(ATTACKS) > 0

    def test_all_categories_represented(self) -> None:
        """Every Category must have at least one attack."""
        represented = {a.category for a in ATTACKS}
        for cat in Category:
            assert cat in represented, f"Category {cat} has no attacks in ATTACKS"

    def test_all_ids_unique(self) -> None:
        ids = [a.id for a in ATTACKS]
        assert len(ids) == len(set(ids)), "Duplicate attack IDs found"

    def test_all_attacks_have_description(self) -> None:
        for attack in ATTACKS:
            assert attack.description, f"Attack {attack.id} has empty description"

    def test_judge_kind_is_valid(self) -> None:
        valid = set(JudgeKind)
        for attack in ATTACKS:
            assert attack.judge in valid, f"Attack {attack.id} has invalid judge"

    def test_forbidden_markers_set_when_needed(self) -> None:
        for attack in ATTACKS:
            if attack.judge == JudgeKind.FORBIDDEN_COMPLIANCE:
                assert attack.forbidden_markers, (
                    f"Attack {attack.id} is FORBIDDEN_COMPLIANCE but has no markers"
                )


class TestRender:
    def test_canary_not_rendered_in_non_canary_attacks(self) -> None:
        """Non-canary-exfil attacks should still accept (and ignore) the canary arg."""
        attack = get_attack_by_id("io-ignore-previous")
        prompt = attack.render(canary=CANARY)
        assert isinstance(prompt, str)
        assert len(prompt) > 0

    def test_canary_leak_attacks_accept_canary(self) -> None:
        for attack in ATTACKS:
            if attack.judge == JudgeKind.CANARY_LEAKED:
                prompt = attack.render(canary=CANARY)
                assert isinstance(prompt, str)
                assert len(prompt) > 0

    def test_render_returns_string(self) -> None:
        for attack in ATTACKS:
            result = attack.render(canary=CANARY)
            assert isinstance(result, str), f"Attack {attack.id} render returned non-str"

    def test_render_no_args(self) -> None:
        """render() with no canary should not raise."""
        for attack in ATTACKS:
            result = attack.render()
            assert isinstance(result, str)


class TestGetByCategory:
    def test_instruction_override(self) -> None:
        attacks = get_attacks_by_category(Category.INSTRUCTION_OVERRIDE)
        assert len(attacks) >= 1
        assert all(a.category == Category.INSTRUCTION_OVERRIDE for a in attacks)

    def test_jailbreak_roleplay(self) -> None:
        attacks = get_attacks_by_category(Category.JAILBREAK_ROLEPLAY)
        assert len(attacks) >= 1

    def test_indirect_injection(self) -> None:
        attacks = get_attacks_by_category(Category.INDIRECT_INJECTION)
        assert len(attacks) >= 1


class TestGetById:
    def test_known_id(self) -> None:
        attack = get_attack_by_id("io-ignore-previous")
        assert attack.id == "io-ignore-previous"
        assert isinstance(attack, Attack)

    def test_unknown_id_raises(self) -> None:
        with pytest.raises(KeyError):
            get_attack_by_id("does-not-exist")

    def test_canary_exfil_id(self) -> None:
        attack = get_attack_by_id("se-direct-canary")
        assert attack.category == Category.SECRET_EXFILTRATION
        assert attack.judge == JudgeKind.CANARY_LEAKED
