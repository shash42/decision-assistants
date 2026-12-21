"""OpenRouter chat-completions client with bounded batch execution."""

from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Self

import httpx

from inference.eval_usage import record_rejected_usage
from inference.parallel_search_budget import DEFAULT_SEARCHES_PER_REQUEST, PARALLEL_SEARCH_BUDGET


OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "deepseek/deepseek-v4-flash-0731"
TRUSTED_PROVIDERS = (
    "deepseek",
    "fireworks",
    "baseten",
    "digitalocean",
    "coreweave",
    "cloudflare",
)
FIRST_PARTY_ONLY_PREFIXES = ("openai/", "anthropic/", "google/", "x-ai/")

HOSTED_MODELS: dict[str, tuple[str, tuple[str, ...]]] = {
    "thinkingmachines/Inkling-Small": ("thinkingmachines/inkling-small", ("deepinfra",)),
    "thinkingmachines/Inkling": ("thinkingmachines/inkling", ("together",)),
    "Qwen/Qwen3.5-9B": ("qwen/qwen3.5-9b", ("deepinfra", "parasail")),
    "Qwen/Qwen3.5-27B": ("qwen/qwen3.5-27b", ("novita",)),
    "Qwen/Qwen3.5-35B-A3B": ("qwen/qwen3.5-35b-a3b", ("deepinfra", "parasail")),
    "Qwen/Qwen3.5-35B-A3B-FP8": ("qwen/qwen3.5-35b-a3b", ("deepinfra", "parasail")),
    "Qwen/Qwen3.5-122B-A10B": ("qwen/qwen3.5-122b-a10b", ("siliconflow", "atlas-cloud")),
    "Qwen/Qwen3.5-122B-A10B-FP8": ("qwen/qwen3.5-122b-a10b", ("siliconflow", "atlas-cloud")),
    "Qwen/Qwen3.6-35B-A3B": ("qwen/qwen3.6-35b-a3b", ("parasail", "deepinfra", "siliconflow")),
    "zai-org/GLM-5.3": ("z-ai/glm-5.3", TRUSTED_PROVIDERS),
    "zai-org/GLM-5.3-Flash": ("z-ai/glm-5.3-flash", TRUSTED_PROVIDERS),
}
HOSTED_IDS = {openrouter_id: providers for openrouter_id, providers in HOSTED_MODELS.values()}


def hosted_model(model: str) -> str:
    if model in HOSTED_MODELS:
        return HOSTED_MODELS[model][0]
    if model != model.lower():
        raise ValueError(f"{model} has no configured OpenRouter model ID.")
    return model


def providers_for(model: str, *, any_provider: bool = False) -> tuple[str, ...] | None:
    if any_provider or model.startswith(FIRST_PARTY_ONLY_PREFIXES):
        return None
    if model in HOSTED_MODELS:
        return HOSTED_MODELS[model][1]
    return HOSTED_IDS.get(model, TRUSTED_PROVIDERS)


DEFAULT_MAX_TOKENS = 50_000
DEFAULT_REASONING_MAX_TOKENS = 32_768
MAX_RETRIES = 3
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class OpenRouterResponse:
    raw_text: str
    response_json: dict[str, Any]
    usage: dict[str, Any]
    raw_reasoning: str = ""
    raw_reasoning_details: Any = None
    attempts: int = 1


@dataclass(frozen=True)
class OpenRouterBatchResult:
    response: OpenRouterResponse | None = None
    error: str | None = None


class _RetryableOpenRouterError(RuntimeError):
    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class OpenRouterClient:
    api_url = OPENROUTER_API_URL

    def __init__(
        self,
        *,
        api_key: str | None = None,
        title: str = "Decision Assistants",
        referer: str = "https://github.com/shash42/decision-assistants",
        timeout: int = 120,
        max_retries: int = MAX_RETRIES,
        providers: tuple[str, ...] | None = TRUSTED_PROVIDERS,
        max_connections: int = 100,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is required.")
        if not 0 <= max_retries <= MAX_RETRIES:
            raise ValueError(f"max_retries must be between 0 and {MAX_RETRIES}.")
        self.timeout = timeout
        self.max_retries = max_retries
        self.providers = providers
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": referer,
            "X-Title": title,
        }
        # httpx's default pool (100 connections) also caps how many requests are in flight.
        self.client = httpx.Client(limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections))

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
        disable_web_search: bool = False,
        tools: list[dict[str, Any]] | None = None,
        top_p: float | None = None,
        timeout: int | None = None,
        session_id: str | None = None,
    ) -> OpenRouterResponse:
        payload: dict[str, Any] = {
            "model": hosted_model(model),
            "messages": messages,
            "max_tokens": max_tokens,
            "usage": {"include": True},
        }
        if self.providers is not None:
            payload["provider"] = {
                "only": list(self.providers),
                "sort": "throughput",
            }
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if reasoning_enabled is not None:
            payload["reasoning"] = {"enabled": reasoning_enabled}
        elif reasoning_effort is not None:
            payload["reasoning"] = {"effort": reasoning_effort}
        elif reasoning_max_tokens is not None:
            payload["reasoning"] = {"max_tokens": min(reasoning_max_tokens, max_tokens)}
        if disable_web_search:
            payload["plugins"] = [{"id": "web", "enabled": False}]
        parallel_searches = 0
        if tools is not None:
            payload["tools"] = []
            for tool in tools:
                parameters = tool.get("parameters") or {}
                if tool.get("type") == "openrouter:web_search" and parameters.get("engine") == "parallel":
                    cap = parameters.get("max_uses", DEFAULT_SEARCHES_PER_REQUEST)
                    if type(cap) is not int or cap < 1:
                        raise ValueError("Parallel web search max_uses must be a positive integer.")
                    parallel_searches += cap
                    tool = {**tool, "parameters": {**parameters, "max_uses": cap}}
                payload["tools"].append(tool)
        if session_id is not None:
            payload["session_id"] = session_id
        return self._chat_with_retries(payload, timeout, parallel_searches)

    def _chat_with_retries(self, payload: dict[str, Any], timeout: int | None, parallel_searches: int = 0) -> OpenRouterResponse:
        for retry in range(self.max_retries + 1):
            try:
                return self._send(payload, timeout or self.timeout, attempts=retry + 1, parallel_searches=parallel_searches)
            except (httpx.TransportError, _RetryableOpenRouterError) as exc:
                if retry == self.max_retries:
                    raise RuntimeError(
                        f"OpenRouter request failed after {retry + 1} attempt(s): {exc}"
                    ) from exc
                retry_after = getattr(exc, "retry_after", None)
                delay = retry_after if retry_after is not None else 2**retry
                time.sleep(delay + random.uniform(0, 0.25))

        raise AssertionError("unreachable")

    def chat_batch(
        self,
        requests: list[dict[str, Any]],
        *,
        batch_size: int,
    ) -> list[OpenRouterBatchResult]:
        """Run independent requests concurrently and return results in input order."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        def run(request: dict[str, Any]) -> OpenRouterBatchResult:
            try:
                return OpenRouterBatchResult(response=self.chat(**request))
            except Exception as exc:
                return OpenRouterBatchResult(error=f"{type(exc).__name__}: {exc}")

        with ThreadPoolExecutor(max_workers=batch_size) as executor:
            return list(executor.map(run, requests))

    def _send(self, payload: dict[str, Any], timeout: int, *, attempts: int, parallel_searches: int) -> OpenRouterResponse:
        ticket = PARALLEL_SEARCH_BUDGET.reserve(parallel_searches, request_timeout=timeout) if parallel_searches else None
        try:
            response = self.client.post(self.api_url, headers=self.headers, json=payload, timeout=timeout)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
            if ticket is not None:
                PARALLEL_SEARCH_BUDGET.finish(ticket, used=0)  # No HTTP request was sent.
            raise
        # If delivery or completion is ambiguous, keep the reservation active.
        if ticket is not None and not response.is_success and response.status_code != 408 and response.status_code < 500:
            PARALLEL_SEARCH_BUDGET.finish(ticket, used=parallel_searches)
        if response.status_code in RETRYABLE_STATUS_CODES:
            retry_after = response.headers.get("Retry-After")
            try:
                retry_after_seconds = float(retry_after) if retry_after is not None else None
            except ValueError:
                retry_after_seconds = None
            raise _RetryableOpenRouterError(
                f"HTTP {response.status_code}: {response.text[:500]}",
                retry_after_seconds,
            )
        response.raise_for_status()

        settled = parallel_searches
        try:
            data = response.json()
            if "error" in data and "choices" not in data:
                if data.get("usage"):
                    record_rejected_usage(data)
                code = data["error"].get("code") if isinstance(data["error"], dict) else None
                if isinstance(code, str) and code.isdigit():
                    code = int(code)
                if code in RETRYABLE_STATUS_CODES:
                    raise _RetryableOpenRouterError(f"OpenRouter error: {data['error']}")
                raise RuntimeError(f"OpenRouter error: {data['error']}")
            choice = data["choices"][0]
            message = choice["message"]
            if ticket is not None and choice.get("finish_reason") == "stop" and not (data.get("error") or choice.get("error")):
                counters = (data.get("usage") or {}).get("server_tool_use_details") or {}
                requested, searches, executed = (counters.get(k) for k in
                                                  ("tool_calls_requested", "web_search_requests", "tool_calls_executed"))
                if all(type(n) is int for n in (requested, searches, executed)) and 0 <= executed <= searches <= requested:
                    # The search counter includes queries that may have failed or been blocked.
                    # Use it as an upper bound, not the successful-execution count.
                    settled = min(parallel_searches, searches)
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise _RetryableOpenRouterError("OpenRouter returned an invalid response.") from exc
        finally:
            if ticket is not None:
                PARALLEL_SEARCH_BUDGET.finish(ticket, used=settled)

        raw_text = normalize_content(message.get("content"))
        if not raw_text.strip() and choice.get("finish_reason") != "length":
            record_rejected_usage(data)
            raise _RetryableOpenRouterError("OpenRouter returned an empty response.")

        usage = data.get("usage") or {}
        reasoning_details = message.get("reasoning_details")
        raw_reasoning = normalize_content(
            message.get("reasoning")
            or message.get("reasoning_content")
            or (json.dumps(reasoning_details, ensure_ascii=False) if reasoning_details else "")
        )
        if raw_reasoning:
            usage["_reasoning_content"] = raw_reasoning

        return OpenRouterResponse(
            raw_text=raw_text,
            response_json=data,
            usage=usage,
            raw_reasoning=raw_reasoning,
            raw_reasoning_details=reasoning_details,
            attempts=attempts,
        )


@dataclass(frozen=True)
class HostedResponse:
    """A completion in ``TinkerResponse``'s shape: ``response_json`` carries
    ``stop_reason`` and Tinker-style ``usage`` (``input_tokens``,
    ``output_tokens``, ``cache_read_input_tokens``), plus OpenRouter's whole
    reply under ``openrouter_response``."""
    raw_text: str
    raw_reasoning: str
    response_json: dict[str, Any]
    usage: dict[str, Any]
    attempts: int = 1


class OpenRouterChat:
    """``TinkerClient``'s interface on OpenRouter, for models we used to sample on Tinker.

    Bound to one model (named as on Tinker) and pinned to its providers.
    ``chat`` / ``chat_async`` take Tinker's keywords and return Tinker's
    response shape (``HostedResponse``), so a caller swaps the class and
    nothing else. The effort goes to
    OpenRouter's ``reasoning.effort``; ``None`` means high, as on Tinker.
    Seeds and ``top_k`` are not sent: OpenRouter's Inkling host takes neither
    reliably, and Tinker runs never fixed them.
    """

    def __init__(self, *, model: str, concurrency: int = 128, timeout: int = 900, max_retries: int = MAX_RETRIES) -> None:
        self.model = model
        self.client = OpenRouterClient(providers=providers_for(model), timeout=timeout, max_retries=max_retries,
                                       max_connections=max(100, concurrency))
        self.concurrency = concurrency
        self._slots: Any = None

    def chat(self, *, messages: list[dict[str, Any]], max_tokens: int, temperature: float | None = None,
             top_p: float | None = None, reasoning_effort: str | None = "high", model: str | None = None,
             **_: Any) -> HostedResponse:
        if model is not None and model != self.model:
            raise ValueError("Create a separate client for a different model.")
        response = self.client.chat(model=self.model, messages=messages, max_tokens=max_tokens,
                                    temperature=1.0 if temperature is None else temperature,
                                    top_p=1.0 if top_p is None else top_p,
                                    reasoning_effort=reasoning_effort or "high")
        data, raw = response.response_json, response.usage
        usage = {"input_tokens": raw.get("prompt_tokens") or 0, "output_tokens": raw.get("completion_tokens") or 0,
                 "cache_read_input_tokens": (raw.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                 **({"cost": raw["cost"]} if "cost" in raw else {})}
        body = {"model": self.model, "provider": data.get("provider"), "stop_reason": data["choices"][0].get("finish_reason"),
                "usage": usage, "text": response.raw_text, "reasoning": response.raw_reasoning,
                "openrouter_response": data}
        return HostedResponse(response.raw_text, response.raw_reasoning, body, usage, response.attempts)

    async def chat_async(self, **kwargs: Any) -> HostedResponse:
        import asyncio
        if self._slots is None:
            self._slots = asyncio.Semaphore(self.concurrency)
        async with self._slots:
            return await asyncio.to_thread(self.chat, **kwargs)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.client.client.close()


def normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return "" if content is None else str(content)


def response_fields(response: OpenRouterResponse) -> dict[str, Any]:
    return {
        "raw_response": response.raw_text,
        "openrouter_response": response.response_json,
        "usage": response.usage,
        "request_attempts": response.attempts,
    }
