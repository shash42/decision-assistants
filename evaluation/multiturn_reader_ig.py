"""Report posterior minus prior Brier skill. GRPO uses posterior skill since the prior is fixed."""

import asyncio
from collections import defaultdict
from hashlib import sha256
from time import monotonic

from evaluation.probabilities import claims_and_schema, parse_probabilities, score_probabilities, spread_brier_skill

from .direct_mcq import messages as prior_messages

UPDATE = """Here is a prediction about the effects from an expert analyst:

{forecast}

Reason about how the prediction changes your beliefs and world model, to then update the probabilities to the claim options compared to what you gave in the previous response. Of course, if the prediction contradicts a claim option you should reduce your probability on it, and if it supports a claim option you should increase your probability on it.

Instructions:
1. For each downstream question, distribute all probability across the listed options. Their probabilities must sum to 1.
2. Return every downstream question and every listed option exactly once. Use each question’s ID (C1, C2, …) as its "claim" value. Use finite numbers between 0 and 1. You will be graded on a proper scoring rule (Brier skill score).

Return strict JSON only, with one entry per downstream question in order. Replace each <number> with a probability:
{schema}
"""


class MultiturnReaderIG:
    def __init__(self, complete, *, spread_unassigned=False, frozen_priors=None, prefix_cache=False):
        self.complete = complete
        self.spread_unassigned = spread_unassigned
        self.priors = {}
        self.locks = defaultdict(asyncio.Lock)
        self.frozen_priors = frozen_priors
        self.prefix_cache = prefix_cache
        self.cache_locks = defaultdict(asyncio.Lock)
        self.cache_until = {}

    async def cached_update(self, update):
        first, prior, forecast = update
        text = prior["content"]
        session = "forecast-prior-" + sha256((first["content"] + "\0" + text).encode()).hexdigest()
        prefix = {"role": "assistant", "content": [{"type": "text", "text": text,
                                                   "cache_control": {"type": "ephemeral"}}]}

        async def send():
            return await self.complete([first, prefix, forecast], session_id=session, with_usage=True)

        if self.cache_until.get(session, 0.) <= monotonic():
            async with self.cache_locks[session]:
                started = monotonic()
                if self.cache_until.get(session, 0.) <= started:
                    result = await send()
                    # The first real forecast warms the cache, not a second prior call.
                    # Leave a margin so this local gate cannot outlive the five-minute cache.
                    self.cache_until[session] = started + 240
                    return result
        return await send()

    async def __call__(self, case, forecast, *, train=False):
        dimensions = case["dimensions"]
        first, = prior_messages(case)
        _, schema = claims_and_schema(dimensions)
        # Including the rendered prompt in the key prevents reusing a prior after a permutation change.
        key = (case["domain"], case["sample_id"], first["content"])
        async with self.locks[key]:
            if key not in self.priors:
                if self.frozen_priors is None:
                    text = await self.complete([first])
                else:
                    lookup = case["domain"], case["sample_id"], sha256(first["content"].encode()).hexdigest()
                    if lookup not in self.frozen_priors:
                        raise ValueError(f"No frozen prior matches {lookup}")
                    text = self.frozen_priors[lookup]
                probabilities = parse_probabilities(text, dimensions, include_catch_all=True)
                self.priors[key] = (text, probabilities)
        text, prior = self.priors[key]
        update = [first, {"role": "assistant", "content": text}, {"role": "user", "content": UPDATE.format(
            forecast=forecast.strip(), schema=schema)}]
        metrics = {}
        if self.prefix_cache and train:
            response, usage = await self.cached_update(update)
            cache = usage.get("prompt_tokens_details") or {}
            read = cache.get("cached_tokens") or 0
            metrics = {"reader_cache_hit": int(read > 0), "reader_cache_read_tokens": read,
                       "reader_cache_write_tokens": cache.get("cache_write_tokens") or 0,
                       "reader_input_tokens": usage.get("prompt_tokens") or 0,
                       "reader_output_tokens": usage.get("completion_tokens") or 0,
                       "reader_cost_usd": usage.get("cost") or 0.}
        else:
            response = await self.complete(update)
        posterior = parse_probabilities(response, dimensions, include_catch_all=True)
        before = score_probabilities(dimensions, prior, include_catch_all=True)
        after = score_probabilities(dimensions, posterior, include_catch_all=True)
        prior_brier = spread_brier_skill(before) if self.spread_unassigned else before["mean_brier_skill"]
        brier = spread_brier_skill(after) if self.spread_unassigned else after["mean_brier_skill"]
        gain = brier - prior_brier
        return {"score": gain, "reward": brier, "response": response, "prior_response": text,
                "metrics": {"prior_brier_skill": prior_brier,
                            "posterior_brier_skill": brier, "brier_skill_gain": gain, **metrics},
                "prior_scores": before, "scores": after}
