"""The same evaluator name resolves to the same callable in eval and RL."""

from functools import partial

from .base_model_perplexity import BaseModelPerplexity
from .direct_mapping import DirectMapping, WRITING_FLAG_WEIGHT
from .direct_mcq import evaluate as direct_mcq
from .multiturn_reader_ig import MultiturnReaderIG

NAMES = ("direct_mapping", "direct_mcq", "multiturn_reader_ig", "base_model_perplexity")


def make_evaluator(name, *, complete=None, target_logprob=None, reward_clip=None, writing_complete=None,
                   spread_unassigned=False, frozen_priors=None, prefix_cache=False,
                   writing_flag_weight=WRITING_FLAG_WEIGHT):
    if name == "direct_mcq":
        return partial(direct_mcq, spread_unassigned=spread_unassigned) if spread_unassigned else direct_mcq
    if name == "base_model_perplexity" and target_logprob is not None:
        return BaseModelPerplexity(target_logprob, reward_clip=reward_clip)
    if name == "multiturn_reader_ig" and complete is not None:
        return MultiturnReaderIG(complete, spread_unassigned=spread_unassigned, frozen_priors=frozen_priors,
                                 prefix_cache=prefix_cache)
    if name == "direct_mapping" and complete is not None:
        return DirectMapping(complete, writing_complete=writing_complete, spread_unassigned=spread_unassigned,
                             writing_flag_weight=writing_flag_weight)
    raise ValueError(f"Unknown evaluator or missing reader for {name!r}. Choose from {NAMES}.")
