"""Group rewards and the IPO token loss used for Qwen 4."""

import torch
import verifiers.v1 as vf
from prime_rl.orchestrator.algo.base import iter_trainable_traces
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm


class ForecastGRPO(GRPOAlgorithm):
    async def score_group(self, episodes):
        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        valid = [trace.reward for trace in traces if trace.metrics.get("format_valid") != 0]
        penalty = min(valid) - 0.25 if valid else 0.0
        for trace in traces:
            if trace.metrics.get("format_valid") == 0:
                trace.rewards["format_invalid_reward"] = vf.Reward(score=penalty - trace.reward, weight=1.)
                trace.reward = penalty
        await super().score_group(episodes)


def ipo_loss(inputs):
    from prime_rl.trainer.rl.loss import LossOutputs

    loss, masked = ipo(inputs)
    return LossOutputs(loss=loss, metrics={"is_masked": masked})


def ipo(inputs):
    mask = inputs.loss_mask
    policy = inputs.trainer_logprobs[mask]
    sampler = inputs.inference_logprobs[mask].detach()
    delta = policy - sampler
    # Compute the absolute probability change accurately near zero.
    change = torch.exp(torch.maximum(policy, sampler)) * -torch.expm1(-delta.abs())
    keep = change <= 0.2
    log_ratio = delta[keep]
    # Bound the importance weight without clipping its log-probability gradient.
    bounded = log_ratio.detach().clamp(log_ratio.new_tensor(0.1).log(), log_ratio.new_tensor(10.).log())
    ratio = (bounded + (log_ratio - log_ratio.detach())).exp()
    policy_loss = -inputs.advantages[mask][keep] * ratio
    # The sampler penalty also covers tokens outside the trust region.
    penalty = delta.square()
    if inputs.loss_weights is not None:
        weights = inputs.loss_weights[mask]
        policy_loss = policy_loss * weights[keep]
        penalty = penalty * weights
    loss = policy_loss.sum() + 0.001 * penalty.sum()
    return loss, (~keep).sum() / max(keep.numel(), 1)
