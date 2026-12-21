"""Use the Qwen 4 renderer and PRIME's token endpoint for standalone generation."""

from threading import Lock
from types import SimpleNamespace

import httpx

from inference.eval_usage import record_rejected_usage


class Qwen4NativeClient:
    def __init__(self, base_url, *, tokenizer, reasoning_effort="high", max_model_len=24576, timeout=600):
        from renderers import Qwen4RendererConfig
        from renderers.base import create_renderer, load_tokenizer

        self.client = httpx.Client(timeout=timeout, trust_env=False, limits=httpx.Limits(max_connections=64))
        self.url = base_url.rstrip("/").removesuffix("/v1") + "/inference/v1/generate"
        self.renderer = create_renderer(load_tokenizer(tokenizer), Qwen4RendererConfig(reasoning_effort=reasoning_effort))
        self.lock = Lock()
        self.max_model_len = max_model_len

    def chat(self, *, model, messages, max_tokens, temperature=None, top_p=None, **_):
        with self.lock:
            prompt = self.renderer.render_ids(messages, add_generation_prompt=True)
            stop_ids = self.renderer.get_stop_token_ids()
        if len(prompt) + max_tokens > self.max_model_len:
            raise ValueError(f"Qwen prompt {len(prompt)} plus output budget {max_tokens} exceeds context")
        response = self.client.post(self.url, json={
            "model": model, "token_ids": prompt,
            "sampling_params": dict(max_tokens=max_tokens, temperature=1. if temperature is None else temperature,
                                    top_p=1. if top_p is None else top_p, top_k=-1, min_p=0.,
                                    stop_token_ids=stop_ids, skip_special_tokens=False),
        })
        if not response.is_success:
            raise ValueError(f"Qwen token generation HTTP {response.status_code}: {response.text[:220]}")
        raw = response.json()
        choice, = raw["choices"]
        ids = choice["token_ids"]
        usage = raw.get("usage") or {"input_tokens": len(prompt), "output_tokens": len(ids)}
        try:
            with self.lock:
                parsed = self.renderer.parse_response(ids, prompt_ids=prompt)
        except Exception:
            record_rejected_usage(raw, usage)
            raise
        if choice.get("finish_reason") == "stop" and (parsed.tool_calls or parsed.reasoning_complete is False):
            record_rejected_usage(raw, usage)
            problem = "tool-call text" if parsed.tool_calls else "unclosed thinking"
            raise ValueError(f"Qwen stopped with {problem}")
        return SimpleNamespace(raw_text=parsed.content, raw_reasoning=parsed.reasoning_content,
                               response_json=raw, usage=usage)
