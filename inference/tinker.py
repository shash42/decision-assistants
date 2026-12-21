"""Native Tinker sampling with the official Inkling renderer.

Reuse one client across concurrent calls. The SDK owns backpressure and transient
retries; callers must not wrap sampling in timeout/cancel/resubmit loops.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import cache
import os
from typing import Any


@dataclass(frozen=True)
class TinkerResponse:
    raw_text: str
    raw_reasoning: str
    response_json: dict[str, Any]
    usage: dict[str, Any]
    attempts: int = 1  # Logical sampling calls; internal SDK retry count is not exposed.


def inkling_reasoning(message):
    content = message["content"]
    if isinstance(content, str):
        return ""
    return "\n".join(part["thinking"] for part in content if part["type"] == "thinking")


@cache
def inkling_renderer(model):
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    return renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))


class TinkerClient:
    def __init__(self, *, model: str, api_key: str | None = None, concurrency: int = 128,
                 model_path: str | None = None):
        import tinker
        key = api_key or os.environ.get('TINKER_API_KEY')
        if not key:
            raise ValueError('TINKER_API_KEY is required.')
        if not model.startswith('thinkingmachines/Inkling'):
            raise ValueError('This chat client uses the official Inkling renderer.')
        self.model = model
        self.slots = asyncio.Semaphore(concurrency)
        self.inkling2 = model.startswith('thinkingmachines/Inkling-2-')
        if self.inkling2:
            self.renderer = inkling_renderer(model)
        else:
            from tml_renderers import tokenizers, v0
            self.renderer = v0.Renderer(tokenizers.o200k_base_chat())
        self.service = tinker.ServiceClient(api_key=key)
        try:
            self.sampling = self.service.create_sampling_client(**(
                {'model_path': model_path} if model_path else {'base_model': model}))
            if self.inkling2:
                self.sampling = self.sampling.result()
        except Exception:
            self.service.close('errored').result()
            raise

    def _prepare(self, *, messages, max_tokens, temperature=None, top_p=None, top_k=None,
                 reasoning_effort='high', seed=None, model=None):
        import tinker
        if model is not None and model != self.model:
            raise ValueError('Create a separate client for a different model.')
        effort = reasoning_effort
        if effort is None or isinstance(effort, str):
            effort = {'none': 0., 'minimal': .1, 'low': .2, 'medium': .7, 'high': .9, 'xhigh': .99}[effort or 'high']
        if self.inkling2:
            prompt = self.renderer.build_generation_prompt(messages, effort=effort)
            parser = self.renderer.parse_response
            stop = self.renderer.get_stop_sequences()
        else:
            from tml_renderers import chat
            spans, parser = self.renderer.render_for_completion_with_effort(
                chat.OpenAIMessage.from_oss_messages(messages), effort=effort)
            prompt = tinker.ModelInput.from_ints([token for span in spans for token in span.span.tokens])
            stop = self.renderer.stop()
        params = tinker.SamplingParams(max_tokens=max_tokens, seed=seed, stop=stop,
            temperature=1. if temperature is None else temperature, top_p=1. if top_p is None else top_p,
            top_k=top_k if top_k and top_k > 0 else -1)
        return prompt, params, parser

    def _response(self, response, prompt, parser):
        sequence, = response.sequences
        if self.inkling2:
            from tinker_cookbook.renderers import get_text_content
            message, termination = parser(sequence.tokens)
            text = get_text_content(message) if termination.is_clean else ''
            reasoning = inkling_reasoning(message)
        else:
            from tml_renderers import chat
            messages = parser.parse_tokens(sequence.tokens) + parser.flush()
            text = '\n'.join(m.content.text for m in messages if isinstance(m.content, chat.Text))
            reasoning = '\n'.join(m.content.text for m in messages if isinstance(m.content, chat.Thinking))
        usage = dict(input_tokens=prompt.length, output_tokens=len(sequence.tokens),
                     cache_read_input_tokens=response.prompt_cache_hit_tokens)
        raw = dict(model=self.model, tokens=sequence.tokens, stop_reason=sequence.stop_reason,
                   usage=usage, text=text, reasoning=reasoning)
        return TinkerResponse(text, reasoning, raw, usage)

    async def chat_async(self, **kwargs):
        async with self.slots:
            prompt, params, parser = self._prepare(**kwargs)
            response = await self.sampling.sample_async(prompt=prompt, num_samples=1, sampling_params=params)
            return self._response(response, prompt, parser)

    def chat(self, **kwargs):
        prompt, params, parser = self._prepare(**kwargs)
        response = self.sampling.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
        return self._response(response, prompt, parser)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.service.close('errored' if exc_type else 'success').result()
