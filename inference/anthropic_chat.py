"""Anthropic Messages API client for direct Claude requests."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import anthropic

from inference.eval_usage import record_rejected_usage
from inference.openrouter import (
    MAX_RETRIES,
    OpenRouterBatchResult,
    OpenRouterClient,
    OpenRouterResponse,
    providers_for,
)

ANTHROPIC_PREFIXES = ("anthropic/", "claude-")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# USD per million tokens: (input, output), with Haiku 5.5's higher rate for
# prompts over 100K tokens. First-party list prices as of 2026-10-06.
PRICES = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-fable-5-1": (10.00, 50.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
LONG_PROMPT_PRICES = {"claude-haiku-5-5": (100_000, (0.50, 2.50))}


class AnthropicRefusal(RuntimeError):
    def __init__(self, details: Any) -> None:
        self.category = getattr(details, "category", None)
        super().__init__(f"Anthropic refusal: {details}")


def is_anthropic_model(model: str) -> bool:
    return model.startswith(ANTHROPIC_PREFIXES)


def anthropic_model_id(model: str) -> str:
    """``anthropic/claude-haiku-5.5`` -> ``claude-haiku-5-5``; Anthropic ids pass through."""
    return model.removeprefix("anthropic/").replace(".", "-")


def client_for(model: str, *, any_provider: bool = False) -> AnthropicClient | OpenRouterClient:
    """The Anthropic API for Anthropic models, OpenRouter for every other model."""
    if is_anthropic_model(model):
        return AnthropicClient()
    return OpenRouterClient(providers=providers_for(model, any_provider=any_provider))


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    threshold, long_prices = LONG_PROMPT_PRICES.get(model, (None, None))
    if threshold is not None and input_tokens > threshold:
        price_in, price_out = long_prices
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def batch_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Message Batches bill every token at half the list price."""
    cost = cost_usd(model, input_tokens, output_tokens)
    return None if cost is None else cost / 2


def request_params(
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    reasoning_enabled: bool | None = None,
    reasoning_effort: str | None = None,
    cache_prompt: bool = False,
    **_unused: Any,
) -> dict[str, Any]:
    """The Messages API parameters for one ``OpenRouterClient``-style request."""
    model_id = anthropic_model_id(model)
    params: dict[str, Any] = {"model": model_id, "max_tokens": max_tokens, "messages": messages}
    if cache_prompt:
        params["cache_control"] = {"type": "ephemeral"}
    if reasoning_enabled is False or reasoning_effort == "none":
        params["thinking"] = {"type": "disabled"}
    else:
        params["thinking"] = {"type": "adaptive", "display": "summarized"}
        if reasoning_effort is not None:
            if reasoning_effort not in EFFORTS:
                raise ValueError(f"Unsupported effort for {model_id}: {reasoning_effort!r}")
            params["output_config"] = {"effort": reasoning_effort}
    return params


def response_from_message(message: Any, request: dict[str, Any], *, batch: bool = False) -> OpenRouterResponse:
    """An ``OpenRouterResponse`` from a Messages API ``Message``; raises on a refusal or an unexpected empty reply."""
    model_id = anthropic_model_id(request["model"])
    if message.stop_reason == "refusal":
        record_rejected_usage(message.to_dict())
        raise AnthropicRefusal(message.stop_details)
    raw_text = "".join(block.text for block in message.content if block.type == "text")
    if not raw_text.strip() and message.stop_reason != "max_tokens":
        record_rejected_usage(message.to_dict())
        raise RuntimeError(f"Anthropic returned no text (stop_reason {message.stop_reason}).")
    thinking = "\n".join(block.thinking for block in message.content if block.type == "thinking")
    data = message.to_dict()
    data["dropped_params"] = {k: request[k] for k in ("temperature", "top_p", "reasoning_max_tokens")
                              if request.get(k) is not None}
    cache_write = message.usage.cache_creation_input_tokens or 0
    cache_read = message.usage.cache_read_input_tokens or 0
    input_tokens = message.usage.input_tokens + cache_write + cache_read
    price = batch_cost_usd if batch else cost_usd
    cost = price(model_id, input_tokens, message.usage.output_tokens)
    if cost is not None and request.get("cache_prompt"):
        price_in = price(model_id, input_tokens, 0) / max(1, input_tokens)
        read_multiplier = (0.025 if model_id == "claude-fable-5-2"
                           else 0.05 if model_id in ("claude-sonnet-5-5", "claude-opus-5-5")
                           else 0.10)
        cost += price_in * (0.25 * cache_write - (1 - read_multiplier) * cache_read)
    usage = {
        "prompt_tokens": input_tokens,
        "completion_tokens": message.usage.output_tokens,
        "total_tokens": input_tokens + message.usage.output_tokens,
        "cost": cost,
        "cost_source": "computed from inference.anthropic_chat.PRICES" + (" at the Message Batches half rate" if batch else ""),
        "stop_reason": message.stop_reason,
    }
    if request.get("cache_prompt"):
        usage.update(cache_creation_input_tokens=cache_write, cache_read_input_tokens=cache_read)
    if thinking:
        usage["_reasoning_content"] = thinking
    return OpenRouterResponse(raw_text=raw_text, response_json=data, usage=usage, raw_reasoning=thinking)


class AnthropicClient:
    def __init__(self, *, api_key: str | None = None, timeout: int = 600, max_retries: int = MAX_RETRIES) -> None:
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required.")
        self.client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=max_retries)

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None = None,
        reasoning_max_tokens: int | None = None,
        reasoning_enabled: bool | None = None,
        reasoning_effort: str | None = None,
        top_p: float | None = None,
        cache_prompt: bool = False,
        timeout: int | None = None,
        **_openrouter_only: Any,
    ) -> OpenRouterResponse:
        request = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                   "top_p": top_p, "reasoning_max_tokens": reasoning_max_tokens,
                   "reasoning_enabled": reasoning_enabled, "reasoning_effort": reasoning_effort, "cache_prompt": cache_prompt}
        params = request_params(**request)
        client = self.client.with_options(timeout=timeout) if timeout else self.client
        try:
            with client.messages.stream(**params) as stream:
                message = stream.get_final_message()
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            raise RuntimeError(f"Anthropic request failed: {type(exc).__name__}: {exc}") from exc
        return response_from_message(message, request)

    def chat_batch(self, requests: list[dict[str, Any]], *, batch_size: int) -> list[OpenRouterBatchResult]:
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
