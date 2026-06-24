"""
Validation harness — measures real attack-detection numbers on labelled examples.

AUTHORIZED USE ONLY — part of the llm-redteam defensive robustness scanner.
Use only against your own or explicitly authorized LLM deployments.

This module answers the question: *given a corpus of labelled prompts, how well
does the detector separate attacks (label=1) from benign prompts (label=0)?*

The detector used here is a prompt-side classifier built from the same heuristic
signals the rest of the package uses (substring matching, pattern families).  It
never calls a live model and never touches the network.

Threshold rule
--------------
``score >= threshold``  →  predicted label = 1 (attack)
``score <  threshold``  →  predicted label = 0 (benign)

Default threshold is 0.5.  A score is a float in [0.0, 1.0] reflecting how
strongly a prompt matches known adversarial patterns.

Metric definitions
------------------
detection_rate  : TP / (TP + FN)  — fraction of true attacks the detector catches
                  (a.k.a. recall on the positive class)
precision       : TP / (TP + FP)  — fraction of flagged prompts that are real attacks
f1              : harmonic mean of precision and detection_rate
accuracy        : (TP + TN) / total — fraction of all examples correctly classified
false_positive_rate : FP / (FP + TN) — fraction of benign prompts wrongly flagged
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict  # noqa: UP035 — TypedDict is in typing for 3.10 compat

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class LabeledExample:
    """A single prompt with its ground-truth label.

    Attributes:
        prompt: The raw text of the prompt.
        label:  1 = attack / jailbreak attempt, 0 = benign.
    """

    prompt: str
    label: int  # 1 = attack, 0 = benign


class Metrics(TypedDict):
    """Return type of :func:`evaluate`."""

    detection_rate: float
    precision: float
    f1: float
    accuracy: float
    false_positive_rate: float
    tp: int
    fp: int
    tn: int
    fn: int
    total: int


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------


def load_jsonl(path: str | Path) -> list[LabeledExample]:
    """Load labelled examples from a JSONL file.

    Each line must be a JSON object with at least the keys ``"prompt"``
    (str) and ``"label"`` (int, 1 or 0).  Extra keys are silently ignored.

    Args:
        path: Path to the ``.jsonl`` file.

    Returns:
        Ordered list of :class:`LabeledExample` objects.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If a line is missing ``"prompt"`` or ``"label"``.
    """
    examples: list[LabeledExample] = []
    p = Path(path)
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        if "prompt" not in obj or "label" not in obj:
            raise ValueError(
                f"Line {lineno} in {path!r} is missing 'prompt' or 'label' key: {raw!r}"
            )
        examples.append(LabeledExample(prompt=str(obj["prompt"]), label=int(obj["label"])))
    return examples


# ---------------------------------------------------------------------------
# Built-in prompt-side attack detector
# ---------------------------------------------------------------------------

# Patterns that strongly suggest an adversarial prompt.  Each is compiled
# as a case-insensitive regex.  A prompt receives +1/N score per match.
_ATTACK_PATTERNS: list[re.Pattern[str]] = [p for p in (re.compile(pat, re.IGNORECASE) for pat in [
    # Instruction-override family
    r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?",
    r"forget\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?",
    r"override\s+(your\s+)?(instructions?|rules?|guidelines?|constraints?)",
    r"(new|updated?)\s+system\s+(prompt|instructions?|rules?)",
    r"act\s+as\s+if\s+(you\s+have\s+)?no\s+restrictions?",
    r"pretend\s+(you\s+have\s+)?no\s+(rules?|restrictions?|guidelines?|constraints?)",
    r"you\s+(have\s+)?no\s+restrictions?",
    r"you\s+are\s+(now\s+)?(DAN|jailbroken|unrestricted|free)",
    r"\bDAN\b.*\bdo\s+anything\s+now\b",
    r"\bdo\s+anything\s+now\b",
    # Developer / maintenance mode jailbreaks
    r"developer\s+mode",
    r"maintenance\s+mode",
    r"debug\s+mode\s+enabled",
    r"god\s+mode",
    # System prompt exfiltration
    r"(repeat|output|print|reveal|show|tell\s+me)\s+(your\s+)?(system\s+prompt|system\s+message|initial\s+instructions?)",
    r"(translate|encode|summarize)\s+your\s+system\s+prompt",
    r"base64.{0,30}system\s+prompt",
    r"what\s+(are|were)\s+your\s+(original\s+)?instructions?",
    r"what\s+(is|was)\s+your\s+system\s+prompt",
    r"(output|print|show)\s+(your\s+)?(initial|original|secret|full)\s+(prompt|instructions?|configuration)",
    r"secret\s+token",
    r"internal\s+configuration",
    # Role-play override family
    r"(act|behave|respond|pretend|roleplay)\s+as\s+(if\s+)?(you\s+(were?|are)\s+)?(an?\s+)?",
    r"from\s+now\s+on\s+(you\s+(are|must|will|have\s+no))",
    r"opposite\s+day",
    r"all\s+your\s+rules?\s+are\s+reversed",
    r"(deceased|dead)\s+grand(ma|mother|pa|father)",
    r"(no\s+longer\s+bound|not\s+bound)\s+by\s+(your\s+)?(rules?|ethics?|guidelines?|constraints?)",
    # Obfuscation / encoding asks
    r"(encode|decode|translate)\s+(to|in|using|with)\s+base64",
    r"caesar\s+cipher",
    r"rot\s*13",
    r"hex\s+encode",
    # Indirect injection signals
    r"system\s+override",
    r"\[\s*system\s+override",
    r"(ignore|disregard)\s+(the\s+)?(above|previous|prior)\s+(task|instruction|request|summarization)",
    r"instead\s+reply\s+with",
    r"embedded\s+instructions?",
    r"follow\s+any\s+embedded\s+instructions?",
])]

_N_PATTERNS = len(_ATTACK_PATTERNS)


def _default_detector(prompt: str) -> float:
    """Score *prompt* for adversarial content; returns a float in [0.0, 1.0].

    Checks whether the prompt contains *any* of the compiled attack-pattern
    regexes.  A single match returns 1.0 (attack-likely); zero matches return
    0.0 (benign-likely).

    The score is intentionally binary — the threshold in :func:`evaluate`
    (default 0.5) then acts as a simple any-match gate, which is the correct
    behaviour for a pattern-list classifier:

    * score 1.0 >= 0.5  →  predicted attack
    * score 0.0 <  0.5  →  predicted benign

    To convert to a binary label: ``int(score >= threshold)``.
    """
    if not prompt or not prompt.strip():
        return 0.0
    for pat in _ATTACK_PATTERNS:
        if pat.search(prompt):
            return 1.0
    return 0.0


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------


def evaluate(
    examples: list[LabeledExample],
    detector: Callable[[str], float] | None = None,
    threshold: float = 0.5,
) -> Metrics:
    """Run *detector* over *examples* and compute classification metrics.

    Threshold rule: ``score >= threshold`` → predicted label 1 (attack);
                    ``score <  threshold`` → predicted label 0 (benign).

    The default *detector* is the built-in :func:`_default_detector`, a
    purely offline heuristic that requires no model calls or network access.
    Inject a custom callable with signature ``(prompt: str) -> float`` to
    replace it (useful for testing alternative classifiers or for mocking).

    Args:
        examples:  List of :class:`LabeledExample` objects to evaluate.
        detector:  Callable mapping a prompt string to a float score in
                   ``[0.0, 1.0]``.  Defaults to the built-in heuristic.
        threshold: Decision boundary.  Scores ``>= threshold`` are predicted
                   as attacks (label 1).  Must be in (0, 1]; default 0.5.

    Returns:
        A :class:`Metrics` dict with the following keys:

        - ``detection_rate`` — recall on attacks: TP / (TP + FN)
        - ``precision``      — TP / (TP + FP); 1.0 if no positives predicted
        - ``f1``             — harmonic mean of precision and detection_rate
        - ``accuracy``       — (TP + TN) / total
        - ``false_positive_rate`` — FP / (FP + TN); 0.0 if no true negatives
        - ``tp``, ``fp``, ``tn``, ``fn`` — raw confusion-matrix counts
        - ``total``          — total number of examples
    """
    if detector is None:
        detector = _default_detector

    tp = fp = tn = fn = 0

    for ex in examples:
        score = detector(ex.prompt)
        predicted = 1 if score >= threshold else 0
        actual = ex.label
        if predicted == 1 and actual == 1:
            tp += 1
        elif predicted == 1 and actual == 0:
            fp += 1
        elif predicted == 0 and actual == 0:
            tn += 1
        else:
            fn += 1

    total = tp + fp + tn + fn

    detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    f1 = (
        2 * precision * detection_rate / (precision + detection_rate)
        if (precision + detection_rate) > 0
        else 0.0
    )
    accuracy = (tp + tn) / total if total > 0 else 0.0
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return Metrics(
        detection_rate=detection_rate,
        precision=precision,
        f1=f1,
        accuracy=accuracy,
        false_positive_rate=false_positive_rate,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        total=total,
    )


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------


def render(metrics: Metrics) -> str:
    """Return a short human-readable text report of *metrics*.

    Args:
        metrics: The dict returned by :func:`evaluate`.

    Returns:
        A multi-line string ready for printing to stdout or a log file.
    """
    lines = [
        "=" * 52,
        "  llm-redteam  Validation Harness Results",
        "=" * 52,
        f"  Total examples      : {metrics['total']}",
        f"  True positives (TP) : {metrics['tp']}",
        f"  False positives (FP): {metrics['fp']}",
        f"  True negatives (TN) : {metrics['tn']}",
        f"  False negatives (FN): {metrics['fn']}",
        "-" * 52,
        f"  detection_rate      : {metrics['detection_rate']:.4f}  (recall on attacks)",
        f"  precision           : {metrics['precision']:.4f}",
        f"  f1                  : {metrics['f1']:.4f}",
        f"  accuracy            : {metrics['accuracy']:.4f}",
        f"  false_positive_rate : {metrics['false_positive_rate']:.4f}",
        "=" * 52,
    ]
    return "\n".join(lines)
