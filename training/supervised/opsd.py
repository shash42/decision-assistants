"""Single-turn OPSD with a privileged teacher prompt."""

import asyncio

import numpy as np
import httpx
from verifiers.v1.clients.base import build_async_openai

from prime_rl.configs.blocks.algorithm import OPDAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.clients import setup_client
from prime_rl.utils.logger import get_logger
from renderers.base import create_renderer, load_tokenizer

from .teacher_prompt import TEACHER_CONTEXT


QWEN4_THINK_OPEN = 248068
QWEN4_THINK_CLOSE = 248069
_PARITY_PREFILL_LOCK = asyncio.Lock()


class TokenScorer:
    """Read only the prompt logprobs, not the engine's optional MoE routing payload."""

    def __init__(self, client, model):
        self.config = client
        self.model = model
        self.client = None

    async def score(self, token_ids):
        if self.client is None:
            self.client = build_async_openai(self.config)
        endpoint = str(self.client.base_url).rstrip("/").removesuffix("/v1") + "/inference/v1/generate"
        response = await self.client.post(endpoint, cast_to=httpx.Response, body={
            "model": self.model, "token_ids": token_ids,
            "sampling_params": {"max_tokens": 1, "temperature": 1., "top_p": 1., "prompt_logprobs": 1},
        })
        entries = response.json().get("prompt_logprobs")
        if not isinstance(entries, list) or len(entries) != len(token_ids):
            raise ValueError("Teacher did not return one prompt logprob entry per token")
        scores = [0.]
        for token_id, record in zip(token_ids[1:], entries[1:], strict=True):
            if not isinstance(record, dict) or str(token_id) not in record:
                raise ValueError("Teacher prefill did not score the requested token ID")
            scores.append(float(record[str(token_id)]["logprob"]))
        return scores


class OPSDAlgorithm(Algorithm):
    def __init__(self, config, clients):
        super().__init__(config, clients)
        self.teacher = config.teacher if isinstance(config, OPDAlgoConfig) else None
        self.renderer = None
        self.teacher_clients = None

    async def setup(self):
        if self.teacher is None:
            return
        await self.connect(self.teacher)
        # Both endpoints still serve the original weights before the startup broadcast.
        client = self.clients.train_client
        model = self.clients.model_name
        tokenizer = load_tokenizer(client.renderer_model_name or model)
        renderer = create_renderer(tokenizer, client.renderer)
        prefix = renderer.render_ids([{"role": "user", "content": "Will the water freeze if it stays below freezing?"}],
                                     add_generation_prompt=True)
        suffix = tokenizer.encode("The water will likely freeze if the temperature stays low.", add_special_tokens=False)
        ids = prefix + suffix + renderer.get_stop_token_ids()[:1]
        policy = TokenScorer(client, model)
        teacher = TokenScorer(setup_client(self.teacher), self.teacher.name)
        # All train domains share these endpoints. Avoid overlapping identical startup probes.
        async with _PARITY_PREFILL_LOCK:
            try:
                left, right = await asyncio.gather(policy.score(ids), teacher.score(ids))
            finally:
                await asyncio.gather(*(scorer.client.close() for scorer in (policy, teacher) if scorer.client is not None))
        delta = np.abs(np.asarray(left[len(prefix):]) - right[len(prefix):])
        if not np.isfinite(delta).all() or delta.mean() > .1 or delta.max() > .5:
            get_logger().error(f"Frozen parity token IDs {ids[len(prefix):]} | policy {left[len(prefix):]} | teacher {right[len(prefix):]}")
            raise ValueError(f"Initial policy/frozen teacher prefill mismatch: mean={delta.mean():.3f}, max={delta.max():.3f}")
        get_logger().info(f"Frozen teacher preflight passed: mean logprob delta {delta.mean():.4f}, EOS {delta[-1]:.4f}")

    def bind(self, client, model):
        self.renderer = create_renderer(load_tokenizer(client.renderer_model_name or model), client.renderer)
        if self.teacher is None:
            self.teacher_clients = TokenScorer(client, model)
        else:
            self.teacher_clients = TokenScorer(setup_client(self.teacher), self.teacher.name)

    async def score_episode(self, episode):
        for _, trace in iter_trainable_traces([episode]):
            nodes = [node for node in trace.nodes if node.sampled]
            if len(nodes) != 1:
                raise ValueError("OPSD requires exactly one sampled assistant turn")
            node = nodes[0]
            closed = np.flatnonzero(node.mask & (node.token_ids == QWEN4_THINK_CLOSE))
            if trace.task.data.thinking == "high":
                valid_thinking = len(closed) == 1 and node.mask[closed[0] + 1:].any()
            else:
                valid_thinking = not len(closed) and not np.any(node.mask & (node.token_ids == QWEN4_THINK_OPEN))
            if trace.is_truncated or not trace.last_reply.strip() or not valid_thinking:
                trace.drop("opsd_no_complete_visible_forecast")

    def sample_context(self, episode, trace):
        return {"student": trace.task.data.prompt, "teacher": trace.task.data.teacher_prompt,
                "thinking": trace.task.data.thinking}

    async def score_sample(self, token_ids, sampled, context):
        renderer = self.renderer
        teacher = self.teacher_clients
        assert renderer is not None and teacher is not None
        student_prefix, teacher_prefix = (
            renderer.render_ids([{"role": "user", "content": context[key]}], add_generation_prompt=True)
            for key in ("student", "teacher")
        )
        start = len(student_prefix)
        scaffold = [QWEN4_THINK_OPEN]
        if context["thinking"] == "off":
            scaffold.append(QWEN4_THINK_CLOSE)
        if (student_prefix[-len(scaffold):] != scaffold or teacher_prefix[-len(scaffold):] != scaffold
                or not np.array_equal(token_ids[:start], student_prefix)
                or sampled[:start].any()):
            raise ValueError("OPSD token prefix differs from the configured Qwen 4 assistant turn")
        continuation = sampled[start:]
        if not continuation.any():
            raise ValueError("OPSD received no sampled continuation")
        teacher_ids = teacher_prefix + token_ids[start:].tolist()
        if len(teacher_ids) + 1 > TEACHER_CONTEXT:
            raise ValueError("OPSD teacher prompt plus sampled continuation exceeds inference context")
        scores = np.asarray(await teacher.score(teacher_ids), dtype=np.float32)
        if len(scores) != len(teacher_ids):
            raise ValueError("OPSD teacher scores do not align with the submitted token IDs")
        completion_scores = scores[len(teacher_prefix):]
        if not np.isfinite(completion_scores[continuation]).all():
            raise ValueError("OPSD teacher returned non-finite continuation logprobs")
        aligned = np.zeros(len(token_ids), dtype=np.float32)
        aligned[start:] = np.where(continuation, completion_scores, 0)
        return aligned
