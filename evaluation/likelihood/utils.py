from __future__ import annotations

import asyncio
import math
import os
from functools import cache
from typing import Any, Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoTokenizer


class ScorerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model: str = ""
    tokenizer: str | None = None
    tokenizer_revision: str | None = None
    backend: Literal["prime", "vllm"] = "prime"
    base_url: str = "http://localhost:8001/v1"
    api_key_var: str = "PRIME_API_KEY"
    headers: dict[str, str] = Field(default_factory=dict)
    max_model_len: int = 32768
    concurrency: int = 32
    request_timeout_seconds: float = 300


@cache
def load_tokenizer(model: str, tokenizer_name: str | None, revision: str | None = None):
    return AutoTokenizer.from_pretrained(
        tokenizer_name or model,
        trust_remote_code=True,
        **({"revision": revision} if revision else {}),
    )


class TokenLikelihoodClient:
    _semaphores: dict[tuple[asyncio.AbstractEventLoop, str, int], asyncio.Semaphore] = {}

    def __init__(self, config: ScorerConfig):
        if not config.model:
            raise ValueError("likelihood scorer is enabled but no model is configured")
        self.config = config
        self.tokenizer = load_tokenizer(config.model, config.tokenizer, config.tokenizer_revision)
        self._clients: dict[asyncio.AbstractEventLoop, AsyncOpenAI] = {}

    def _client(self, loop: asyncio.AbstractEventLoop) -> AsyncOpenAI:
        for stale in [key for key in self._clients if key.is_closed()]:
            self._clients.pop(stale, None)
        if loop not in self._clients:
            headers = dict(self.config.headers)
            api_key = os.environ.get(self.config.api_key_var) or "EMPTY"
            headers.setdefault("Authorization", f"Bearer {api_key}")
            self._clients[loop] = AsyncOpenAI(
                base_url=self.config.base_url,
                api_key=api_key,
                default_headers=headers,
                timeout=self.config.request_timeout_seconds,
            )
        return self._clients[loop]

    async def aclose(self) -> None:
        clients, self._clients = list(self._clients.values()), {}
        for client in clients:
            if hasattr(client, "close"):
                await client.close()

    async def prefill(
        self, sequences: list[list[int]]
    ) -> list[list[float | None]]:
        if self.config.backend == "vllm":
            from inference.token_logprobs import vllm_prefill_logprobs as prefill_logprobs
        else:
            from prime_rl.utils.client import prefill_logprobs

        loop = asyncio.get_running_loop()
        base = self.config.base_url.rstrip("/").removesuffix("/v1")
        semaphore = self._semaphores.setdefault(
            (loop, base, self.config.concurrency),
            asyncio.Semaphore(self.config.concurrency),
        )
        client = self._client(loop)

        async def score(token_ids: list[int]) -> list[float | None]:
            async with semaphore:
                return await prefill_logprobs(client, self.config.model, token_ids)

        return await asyncio.gather(*(score(ids) for ids in sequences))


def target_metrics(
    token_ids: list[int],
    positions: range,
    logprobs: list[float | None],
    tokenizer: Any,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    rows = [
        {
            "position": position,
            "token_id": token_ids[position],
            "token_text": tokenizer.decode(
                [token_ids[position]], clean_up_tokenization_spaces=False
            ),
            "logprob": logprobs[position] if position < len(logprobs) else None,
        }
        for position in positions
    ]
    values = [row["logprob"] for row in rows if row["logprob"] is not None]
    metrics = {
        "valid": float(bool(rows) and len(values) == len(rows) and all(math.isfinite(v) for v in values)),
        "target_token_count": float(len(rows)),
        "target_scored_token_count": float(len(values)),
    }
    if values:
        metrics["target_logprob_sum"] = sum(values)
    return metrics, rows
