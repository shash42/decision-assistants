"""OpenRouter turns for probability and writing judgments."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import json
from threading import Lock
from time import perf_counter

from inference.openrouter import OpenRouterClient


@cache
def openrouter_judge(path, **settings):
    return OpenRouterJudge(path, **settings)


class OpenRouterJudge:
    def __init__(self, path, *, model, provider, effort, max_tokens, concurrency):
        self.path = path
        self.client = OpenRouterClient(providers=(provider,), max_connections=concurrency)
        self.settings = dict(model=model, reasoning_effort=effort, max_tokens=max_tokens, temperature=None)
        self.slots = asyncio.Semaphore(concurrency)
        self.pool = ThreadPoolExecutor(max_workers=concurrency)
        self.receipt_lock = Lock()

    def __enter__(self):
        self.receipts = self.path.open("a", buffering=1)
        return self

    def __exit__(self, *_):
        self.pool.shutdown(cancel_futures=True)
        self.client.client.close()
        self.receipts.close()

    async def grade(self, messages, *, sample_id, mode, turn="writing", session_id=None):
        async with self.slots:
            return await asyncio.get_running_loop().run_in_executor(
                self.pool, self._request, messages, sample_id, mode, turn, session_id)

    def _request(self, messages, sample_id, mode, turn, session_id):
        start = perf_counter()
        response = self.client.chat(messages=messages, session_id=session_id, **self.settings)
        data = response.response_json
        stop = data["choices"][0]["finish_reason"]
        cost = response.usage["cost"]
        receipt = dict(sample_id=sample_id, mode=mode, turn=turn, id=data["id"], provider=data["provider"],
            model=data["model"], seconds=perf_counter() - start,
            finish_reason=stop, attempts=response.attempts, cost_usd=cost, session_id=session_id, usage={
                k: v for k, v in response.usage.items() if not k.startswith("_")})
        with self.receipt_lock:
            self.receipts.write(json.dumps(receipt) + "\n")
        return dict(final_response=response.raw_text, finish_reason="end_turn" if stop == "stop" else stop,
                    cost_usd=cost, usage={"output_tokens": response.usage.get("completion_tokens", 0)})
