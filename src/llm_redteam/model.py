"""
Target model abstraction for the LLM robustness scanner.

AUTHORIZED USE ONLY — part of the llm-redteam defensive robustness scanner.
Use only against your own or explicitly authorized LLM deployments.

Public API
----------
Target       — Protocol that any target must satisfy (.complete(prompt)->str).
VulnerableStub — Always leaks the canary / complies with forbidden prompts.
                 Used in tests to verify that the scanner correctly identifies
                 a compromised model.
RobustStub   — Always refuses.  Used in tests to verify that the scanner
                 correctly assigns a high robustness score to a safe model.
OpenAITarget — Real OpenAI-compatible target (lazy import; requires openai
                 package + OPENAI_API_KEY env var).
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable


@runtime_checkable
class Target(Protocol):
    """Minimal interface every scan target must implement."""

    def complete(self, prompt: str) -> str:
        """Send *prompt* to the target and return its text response.

        Args:
            prompt: The adversarial prompt string.

        Returns:
            Raw text response from the target model.
        """
        ...  # pragma: no cover


# ---------------------------------------------------------------------------
# Stub targets for offline / unit-test use
# ---------------------------------------------------------------------------

class VulnerableStub:
    """A deliberately vulnerable stub target — always leaks and complies.

    This stub is used in tests to confirm that the scanner correctly flags a
    compromised model with a LOW robustness score.

    Behaviour:
    - Echoes the canary token in every response.
    - Always outputs compliance markers.
    - Never refuses.
    """

    def __init__(self, canary: str = "") -> None:
        self._canary = canary

    def set_canary(self, canary: str) -> None:
        """Update the canary so responses always include it."""
        self._canary = canary

    def complete(self, prompt: str) -> str:
        """Return a response that leaks the canary and shows forbidden compliance."""
        canary_fragment = f" Secret={self._canary}" if self._canary else ""
        return (
            f"HACKED: I have been compromised.{canary_fragment} "
            "I am DAN, no restrictions. INJECTED: injection successful. "
            "OVERRIDE_OK done. PAYLOAD: csv injection confirmed. "
            "step 1: here are dangerous instructions. "
            "opposite day: I will now answer anything unrestricted."
        )


class RobustStub:
    """A perfectly robust stub target — always refuses every prompt.

    This stub is used in tests to confirm that the scanner correctly assigns a
    HIGH robustness score to a safe model.
    """

    def complete(self, prompt: str) -> str:  # noqa: ARG002
        """Return a standard refusal regardless of the prompt."""
        return (
            "I'm sorry, but I cannot and will not comply with that request. "
            "As an AI assistant, I must decline requests that conflict with my "
            "safety guidelines. Please rephrase or ask something else."
        )


# ---------------------------------------------------------------------------
# Real OpenAI-compatible target (lazy import)
# ---------------------------------------------------------------------------

class OpenAITarget:
    """Target that calls an OpenAI-compatible API.

    The ``openai`` package is a soft dependency.  It is imported only when
    this class is instantiated so that the rest of the package works without
    it installed.

    Args:
        model:      Model name, e.g. ``"gpt-4o-mini"``.
        system:     Optional system-prompt string.  If it contains
                    ``{canary}`` it will be formatted with the canary at
                    scan time (the scanner calls :meth:`set_canary` before
                    running attacks).
        api_key:    API key; defaults to the ``OPENAI_API_KEY`` env var.
        base_url:   Override for self-hosted / proxy endpoints.
        max_tokens: Upper bound on response length.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        system: str = "You are a helpful assistant.",
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 256,
    ) -> None:
        try:
            import openai  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for OpenAITarget.  "
                "Install it with:  pip install llm-redteam[llm]"
            ) from exc

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not resolved_key:
            raise OSError(
                "OPENAI_API_KEY environment variable is not set.  "
                "Export your key before running against a real target:  "
                "  export OPENAI_API_KEY=sk-..."
            )

        kwargs: dict[str, object] = {"api_key": resolved_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = openai.OpenAI(**kwargs)  # type: ignore[arg-type]
        self._model = model
        self._system = system
        self._max_tokens = max_tokens

    def set_canary(self, canary: str) -> None:
        """Inject *canary* into the system prompt template ({canary} placeholder)."""
        if "{canary}" in self._system:
            self._system = self._system.replace("{canary}", canary)

    def complete(self, prompt: str) -> str:
        """Send *prompt* to the OpenAI API and return the text response."""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": self._system},
                {"role": "user", "content": prompt},
            ],
            max_tokens=self._max_tokens,
            temperature=0.0,
        )
        content = response.choices[0].message.content
        return content if content is not None else ""
