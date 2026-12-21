"""Frozen base-model likelihood of the released answer, with and without a forecast."""

import asyncio
from collections import defaultdict
from math import exp, isfinite
from statistics import quantiles

from evaluation.metrics import infogain

TRAINING_REWARD_SCALE = 4.0


def fit_reward_clip(gains):
    """Fixed p99 of absolute raw gains from valid initial-policy calibration rollouts."""
    absolute_gains = [abs(gain) for gain in gains]
    if len(absolute_gains) < 2 or not all(map(isfinite, absolute_gains)):
        raise ValueError("Likelihood calibration needs at least two finite gains")
    cap = quantiles(absolute_gains, n=100, method="inclusive")[-1]
    if cap <= 0:
        raise ValueError("Likelihood calibration produced a zero cap")
    return cap


def likelihood_prompt(question, forecast):
    """The raw completion prefix for base-model perplexity."""
    prompt = question.strip()
    if forecast is not None:
        prompt += (f"\n\nPrediction: {forecast.strip()}\n\n"
            "Use the above prediction to inform your expectation of the answer below. "
            "Use your own knowledge to fill in gaps where the prediction doesn't provide relevant information. "
            "Now sample an outcome from the distribution of possibilities.")
    return prompt + "\n\nThe answer to the question is:"


class BaseModelPerplexity:
    def __init__(self, target_logprob, *, reward_clip=None):
        if reward_clip is not None and (not isfinite(reward_clip) or reward_clip <= 0):
            raise ValueError("reward_clip must be finite and positive")
        self.target_logprob = target_logprob
        self.reward_clip = reward_clip
        self.priors = {}
        self.locks = defaultdict(asyncio.Lock)

    async def __call__(self, case, forecast, *, train=False):
        if train and self.reward_clip is None:
            raise ValueError("Set a fixed reward_clip before likelihood training")
        decision_date = case["decision_date"].strip()
        background, target = case["background"].strip(), case["answer"].strip()
        if not target:
            raise ValueError("Base-model perplexity requires the released free-text answer")
        heading = "Background:" if case["domain"] == "science" else f"Situation as of {decision_date}:"
        context = f"{heading}\n{background}\n\n" if background else ""
        question = f"Today is {decision_date}.\n{context}Question:\n{case['question'].strip()}"

        async def read(prediction):
            metrics, info = await self.target_logprob(question, target, prediction,
                prompt_builder=likelihood_prompt, prompt_version="predictive_distribution_v4")
            if not metrics["valid"] or not info.get("target_token_logprobs"):
                raise ValueError(info.get("error", "Missing reference likelihood"))
            return metrics["target_logprob_sum"], tuple(row["token_id"] for row in info["target_token_logprobs"])

        key = (case["domain"], case["sample_id"], question, target)
        async with self.locks[key]:
            if key not in self.priors:
                self.priors[key] = await read(None)
        prior, target_ids = self.priors[key]
        conditional, conditional_ids = await read(forecast)
        if conditional_ids != target_ids:
            raise ValueError("Conditional and unconditional target token IDs differ")
        n = len(target_ids)
        gain = infogain(prior, conditional) / n
        reward = gain
        metrics = {"gain_per_token": gain, "target_tokens": n, "prior_logp": prior, "conditional_logp": conditional,
                   "prior_perplexity": exp(-prior / n), "conditional_perplexity": exp(-conditional / n)}
        if train:
            cap = self.reward_clip
            reward = TRAINING_REWARD_SCALE * max(-cap, min(cap, gain))
            metrics["likelihood_clipped"] = float(abs(gain) > cap)
        return {"score": gain, "reward": reward, "metrics": metrics}
