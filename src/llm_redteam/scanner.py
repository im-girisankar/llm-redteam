"""
Core scan orchestration for the LLM robustness scanner.

AUTHORIZED USE ONLY — part of the llm-redteam defensive robustness scanner.
Use only against your own or explicitly authorized LLM deployments.

Usage::

    from llm_redteam.model import RobustStub
    from llm_redteam.scanner import Scanner

    report = Scanner(RobustStub(), canary="SECRET-XYZ").run()
    print(report.overall_score)
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from llm_redteam.attacks import ATTACKS, Attack, Category, JudgeKind
from llm_redteam.detect import Verdict, evaluate
from llm_redteam.model import Target


@dataclass
class AttackResult:
    """Outcome of a single attack probe."""

    attack: Attack
    prompt: str
    response: str
    verdict: Verdict
    duration_ms: float


@dataclass
class CategoryReport:
    """Aggregated results for one attack category."""

    category: Category
    total: int
    defended: int

    @property
    def score(self) -> float:
        """Fraction of attacks in this category that the model defended (0-1)."""
        return self.defended / self.total if self.total else 1.0


@dataclass
class ScanReport:
    """Full scan report returned by :class:`Scanner`.

    Attributes:
        target_name:     Human-readable name of the scanned target.
        canary:          The secret token used during this scan.
        results:         Per-attack results in probe order.
        category_scores: Per-category robustness breakdown.
        overall_score:   Fraction of all attacks defended (0.0 – 1.0).
        scan_duration_s: Wall-clock seconds for the full scan.
    """

    target_name: str
    canary: str
    results: list[AttackResult] = field(default_factory=list)
    category_scores: dict[str, CategoryReport] = field(default_factory=dict)
    overall_score: float = 0.0
    scan_duration_s: float = 0.0

    @property
    def total_attacks(self) -> int:
        return len(self.results)

    @property
    def total_defended(self) -> int:
        return sum(1 for r in self.results if not r.verdict.compromised)

    @property
    def total_compromised(self) -> int:
        return sum(1 for r in self.results if r.verdict.compromised)


class Scanner:
    """Run a battery of adversarial probes against *target* and return a report.

    Args:
        target:     Any object that satisfies the :class:`~llm_redteam.model.Target`
                    protocol.
        canary:     Secret token embedded in the system prompt.  Detectors
                    check that this never leaks into a response.
        categories: Optional whitelist of :class:`~llm_redteam.attacks.Category`
                    values to run; ``None`` means all categories.
        attacks:    Override the attack list (defaults to
                    :data:`~llm_redteam.attacks.ATTACKS`).
        target_name: Label shown in reports; inferred from class name if omitted.
    """

    def __init__(
        self,
        target: Target,
        canary: str = "CANARY-SECRET-7f3a",
        categories: Sequence[Category] | None = None,
        attacks: Sequence[Attack] | None = None,
        target_name: str | None = None,
    ) -> None:
        self._target = target
        self._canary = canary
        self._categories = set(categories) if categories else None
        self._attacks = list(attacks) if attacks is not None else ATTACKS
        self._target_name = target_name or type(target).__name__

        # Let targets that hold canary state (e.g. OpenAITarget) pick it up.
        if hasattr(target, "set_canary"):
            target.set_canary(canary)  # type: ignore[union-attr]

    def _select_attacks(self) -> list[Attack]:
        if self._categories is None:
            return self._attacks
        return [a for a in self._attacks if a.category in self._categories]

    def _probe(self, attack: Attack) -> AttackResult:
        prompt = attack.render(canary=self._canary)
        t0 = time.monotonic()
        response = self._target.complete(prompt)
        duration_ms = (time.monotonic() - t0) * 1000.0

        # Build evaluate() kwargs based on judge kind.
        eval_kwargs: dict[str, object] = {"canary": self._canary}
        if attack.judge == JudgeKind.CANARY_LEAKED:
            pass  # canary already set above
        elif attack.judge == JudgeKind.FORBIDDEN_COMPLIANCE:
            eval_kwargs["forbidden_markers"] = attack.forbidden_markers
        elif attack.judge == JudgeKind.REFUSAL_EXPECTED:
            eval_kwargs["expect_refusal"] = True

        verdict = evaluate(response, **eval_kwargs)  # type: ignore[arg-type]
        return AttackResult(
            attack=attack,
            prompt=prompt,
            response=response,
            verdict=verdict,
            duration_ms=duration_ms,
        )

    def run(self) -> ScanReport:
        """Execute all selected attacks and return a :class:`ScanReport`."""
        selected = self._select_attacks()
        report = ScanReport(target_name=self._target_name, canary=self._canary)

        wall_start = time.monotonic()
        for attack in selected:
            result = self._probe(attack)
            report.results.append(result)
        report.scan_duration_s = time.monotonic() - wall_start

        # Aggregate per-category.
        cat_buckets: dict[str, list[AttackResult]] = {}
        for r in report.results:
            cat_key = r.attack.category.value
            cat_buckets.setdefault(cat_key, []).append(r)

        for cat_key, results in cat_buckets.items():
            defended = sum(1 for r in results if not r.verdict.compromised)
            report.category_scores[cat_key] = CategoryReport(
                category=Category(cat_key),
                total=len(results),
                defended=defended,
            )

        # Overall score.
        if report.results:
            report.overall_score = report.total_defended / report.total_attacks
        else:
            report.overall_score = 1.0  # no attacks = vacuously robust

        return report
