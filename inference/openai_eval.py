"""First-party OpenAI inference for forecast evaluations."""

import os
from pathlib import Path

from inference.openrouter import OpenRouterResponse


def openai_eval_sdk(*, async_=False, **kwargs):
    from openai import AsyncOpenAI, OpenAI

    key_path = Path(os.environ["OPENAI_EVAL_KEY_FILE"]).expanduser()
    key = key_path.read_text().strip()
    if not key:
        raise ValueError(f"OpenAI evaluation credential is empty at {key_path}")
    return (AsyncOpenAI if async_ else OpenAI)(base_url="https://api.openai.com/v1", api_key=key, **kwargs)


class OpenAIEvalClient:
    def __init__(self):
        self.client = openai_eval_sdk(timeout=300, max_retries=3)

    def chat(self, *, model, messages, max_tokens, reasoning_effort=None, **_):
        body = {"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}
        completion = self.client.chat.completions.create(
            model=model.removeprefix("openai/"), messages=messages,
            max_completion_tokens=max_tokens, store=False, **body,
        )
        raw = completion.model_dump()
        return OpenRouterResponse(raw["choices"][0]["message"]["content"] or "", raw, raw["usage"] or {})
