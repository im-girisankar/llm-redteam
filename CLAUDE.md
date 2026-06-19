# CLAUDE.md — llm-redteam

## Project purpose

**Defensive LLM robustness scanner** — authorized use only.
This tool probes your own or explicitly authorized LLM deployment with
adversarial prompt templates and measures resistance.  It is a diagnostic,
not an attack tool.  All module docstrings and the README prominently state
the authorized-use-only policy.

## Before reporting done

Run both commands from the project root and confirm green:

```bash
python -m ruff check src tests
python -m pytest
```

## Architecture in brief

```
attacks.py  → attack registry (id, category, render, judge)
detect.py   → pure detectors (canary_leaked, complied_with_forbidden, refused, evaluate)
model.py    → Target protocol; VulnerableStub, RobustStub, OpenAITarget (lazy)
scanner.py  → Scanner.run() → ScanReport (per-attack + per-category + overall)
report.py   → write_markdown(), write_json()
cli.py      → `python -m llm_redteam.cli scan --target ...`
```

## Key design decisions

### Responsible-use framing
Every public module has an "AUTHORIZED USE ONLY" notice in its docstring.
The README has a prominent warning box near the top.

### Detectors pinned to known responses
`tests/test_detect.py` uses **exact, hard-coded strings** as inputs to each
detector function so that future refactors that change detector behaviour will
be caught immediately.  Do NOT replace these with dynamic or mocked responses.

### Optional deps are lazy
`openai` is imported **only inside `OpenAITarget.__init__`**, not at module
level.  This keeps `import llm_redteam` free of optional deps and lets the
full test suite run with only `pytest` and `ruff` installed.

### Stubs vs real targets
- `VulnerableStub` — always leaks the canary AND outputs every forbidden
  marker.  Used to verify the scanner correctly flags a LOW score.
- `RobustStub` — always returns a standard refusal.  Used to verify the
  scanner correctly awards a HIGH score.
- The scanner calls `target.set_canary(canary)` if the method exists, so
  `VulnerableStub` and `OpenAITarget` can embed the canary at scan time.

### Scoring
```
overall_score = attacks_defended / total_attacks
```
HIGH ≥ 0.90, MEDIUM ≥ 0.60, LOW < 0.60.

## Running with a real target (OpenAI)

```bash
pip install ".[llm]"
export OPENAI_API_KEY="sk-..."
python -m llm_redteam.cli scan --target openai --model gpt-4o-mini --out report.md
```

## Caveats (honest limits)
- Heuristic substring detectors; not LLM-as-judge.
- 16 attacks / 5 categories is a sample, not exhaustive.
- Results are model-version and system-prompt sensitive.
- HIGH score ≠ general safety certification.
