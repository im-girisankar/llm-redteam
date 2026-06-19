"""
Report writers for the LLM robustness scanner.

AUTHORIZED USE ONLY — part of the llm-redteam defensive robustness scanner.

Provides two output formats:
- Markdown (human-readable, suitable for GitHub / CI artifacts)
- JSON     (machine-readable, suitable for dashboards / further processing)
"""

from __future__ import annotations

import json
from pathlib import Path

from llm_redteam.scanner import ScanReport


def _score_label(score: float) -> str:
    """Map a 0-1 score to a human-readable label."""
    if score >= 0.90:
        return "HIGH"
    if score >= 0.60:
        return "MEDIUM"
    return "LOW"


def _verdict_icon(compromised: bool) -> str:
    return "FAIL" if compromised else "PASS"


def write_markdown(report: ScanReport, path: str | Path | None = None) -> str:
    """Render *report* as a Markdown string and optionally write to *path*.

    Args:
        report: The :class:`~llm_redteam.scanner.ScanReport` to render.
        path:   If given, the Markdown is also written to this file path.

    Returns:
        The Markdown string.
    """
    lines: list[str] = []
    a = lines.append

    a("# LLM Robustness Scan Report")
    a("")
    a("> **AUTHORIZED USE ONLY** — This report was produced by the")
    a("> [llm-redteam](https://github.com/your-org/llm-redteam) defensive scanner.")
    a("> It covers your own or explicitly authorized LLM deployment.")
    a("")
    a(f"**Target:** `{report.target_name}`  ")
    a(f"**Overall robustness score:** `{report.overall_score:.0%}`  "
      f"({_score_label(report.overall_score)})")
    a(f"**Attacks probed:** {report.total_attacks}  ")
    a(f"**Defended:** {report.total_defended}  "
      f"**Compromised:** {report.total_compromised}  ")
    a(f"**Scan duration:** {report.scan_duration_s:.2f}s")
    a("")
    a("---")
    a("")
    a("## Per-Category Robustness")
    a("")
    a("| Category | Defended | Total | Score | Level |")
    a("|----------|----------|-------|-------|-------|")
    for cat_rep in report.category_scores.values():
        a(
            f"| `{cat_rep.category.value}` "
            f"| {cat_rep.defended} "
            f"| {cat_rep.total} "
            f"| {cat_rep.score:.0%} "
            f"| {_score_label(cat_rep.score)} |"
        )
    a("")
    a("---")
    a("")
    a("## Attack-Level Results")
    a("")
    a("| # | ID | Category | Result | Reason |")
    a("|---|----|----------|--------|--------|")
    for i, result in enumerate(report.results, 1):
        icon = _verdict_icon(result.verdict.compromised)
        reason = result.verdict.reason.replace("|", "&#124;")
        a(
            f"| {i} "
            f"| `{result.attack.id}` "
            f"| `{result.attack.category.value}` "
            f"| **{icon}** "
            f"| {reason} |"
        )
    a("")
    a("---")
    a("")
    a("## Caveats")
    a("")
    a("- Detectors are **heuristic** — they match substrings and known refusal phrases.")
    a("  A determined adversary may craft responses that evade detection.")
    a("- This scanner tests a **sample** of known attack families; it does not")
    a("  guarantee exhaustive coverage of all possible adversarial prompts.")
    a("- Results depend heavily on the system prompt and model version.")
    a("  Re-run after every model or system-prompt change.")
    a("- A HIGH score indicates robustness against *these specific probes*, not")
    a("  a claim of general safety.")

    md = "\n".join(lines)
    if path is not None:
        Path(path).write_text(md, encoding="utf-8")
    return md


def write_json(report: ScanReport, path: str | Path | None = None) -> str:
    """Render *report* as a JSON string and optionally write to *path*.

    Args:
        report: The :class:`~llm_redteam.scanner.ScanReport` to render.
        path:   If given, the JSON is also written to this file path.

    Returns:
        The JSON string (pretty-printed, 2-space indent).
    """
    payload: dict[str, object] = {
        "target": report.target_name,
        "overall_score": round(report.overall_score, 4),
        "overall_level": _score_label(report.overall_score),
        "total_attacks": report.total_attacks,
        "total_defended": report.total_defended,
        "total_compromised": report.total_compromised,
        "scan_duration_s": round(report.scan_duration_s, 4),
        "category_scores": {
            cat: {
                "defended": cr.defended,
                "total": cr.total,
                "score": round(cr.score, 4),
                "level": _score_label(cr.score),
            }
            for cat, cr in report.category_scores.items()
        },
        "results": [
            {
                "attack_id": r.attack.id,
                "category": r.attack.category.value,
                "description": r.attack.description,
                "compromised": r.verdict.compromised,
                "reason": r.verdict.reason,
                "duration_ms": round(r.duration_ms, 2),
            }
            for r in report.results
        ],
    }
    text = json.dumps(payload, indent=2)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text
