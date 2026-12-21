"""Chat client for self-hosted OpenAI-compatible servers."""

from __future__ import annotations

import os
from typing import Any

from inference.openrouter import (
    DEFAULT_REASONING_MAX_TOKENS,
    MAX_RETRIES,
    OpenRouterClient,
    OpenRouterResponse,
)

# Modal cold starts and long reasoning both outlast OpenRouter's 120 s default.
DEFAULT_TIMEOUT = 900


class OpenAICompatibleClient(OpenRouterClient):
    def __init__(
        self,
        *,
        base_url: str,
        api_key_var: str = "MODAL_API_KEY",
        timeout: int = DEFAULT_TIMEOUT,
        max_retries: int = MAX_RETRIES,
        max_connections: int = 100,
    ) -> None:
        api_key = os.environ.get(api_key_var)
        if not api_key:
            raise ValueError(f"{api_key_var} is required for {base_url}.")
        super().__init__(api_key=api_key, timeout=timeout, max_retries=max_retries, providers=None, max_connections=max_connections)
        self.api_url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None,
        reasoning_max_tokens: int | None = DEFAULT_REASONING_MAX_TOKENS,
        reasoning_enabled: bool | None = None,
        reasoning_effort: str | None = None,
        top_p: float | None = None,
        timeout: int | None = None,
        top_logprobs: int | None = None,
        **_: Any,
    ) -> OpenRouterResponse:
        """One completion. ``reasoning_enabled=False`` switches thinking off.

        ``top_logprobs`` asks for that many alternatives per generated token;
        they come back in ``response_json`` (``choices[0].logprobs``).

        The effort goes to the chat template as ``reasoning_effort``: GLM-5.3
        reads it (``low`` / ``high``, anything else is ``max``) and Qwen ignores
        it. ``reasoning_max_tokens`` has no vLLM equivalent; ``max_tokens``
        bounds reasoning and answer together.
        """
        template: dict[str, Any] = {"enable_thinking": reasoning_enabled is not False}
        if reasoning_effort is not None:
            template["reasoning_effort"] = reasoning_effort
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "chat_template_kwargs": template,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if top_logprobs is not None:
            payload.update(logprobs=True, top_logprobs=top_logprobs)
        return self._chat_with_retries(payload, timeout, 0)
