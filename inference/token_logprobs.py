"""Strict supplied-token likelihoods from a standard vLLM completions endpoint."""
from __future__ import annotations

import math


def parse_vllm_prompt_logprobs(response: dict, token_ids: list[int], model: str) -> list[float | None]:
    if response.get("model") != model or len(response.get("choices", [])) != 1:
        raise ValueError("Unexpected likelihood model or completion count")
    choice = response["choices"][0]
    if choice.get("prompt_token_ids") != token_ids:
        raise ValueError("Server changed the supplied prompt token IDs")
    entries = choice.get("prompt_logprobs")
    if not isinstance(entries, list) or len(entries) != len(token_ids):
        raise ValueError("Server must return one prompt-logprob entry per supplied token")
    values = []
    for position, (token_id, entry) in enumerate(zip(token_ids, entries, strict=True)):
        if position == 0 and entry is None:
            values.append(None)  # The first token has no preceding context.
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Missing prompt log probability at position {position}")
        observed = entry.get(str(token_id), entry.get(token_id))
        value = observed.get("logprob") if isinstance(observed, dict) else None
        if not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"Missing/nonfinite observed-token probability at position {position}")
        values.append(float(value))
    return values


async def vllm_prefill_logprobs(client, model: str, token_ids: list[int]) -> list[float | None]:
    response = await client.completions.create(
        model=model, prompt=token_ids, max_tokens=1, temperature=1.0, top_p=1.0,
        extra_body={"prompt_logprobs": 1, "return_token_ids": True, "add_special_tokens": False},
    )
    return parse_vllm_prompt_logprobs(response.model_dump(), token_ids, model)
