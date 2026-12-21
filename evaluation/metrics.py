from statistics import fmean
from collections.abc import Mapping, Sequence


def brier_skill(probabilities: Mapping[str, float], correct: str) -> float:
    """One minus multiclass Brier loss over the supplied options.

    For nonnegative probabilities summing to at most one, the range is [-1, 1].
    Uniform over K options scores 1/K; this is not skill relative to uniform.
    """
    return 2 * probabilities[correct] - sum(
        value**2 for value in probabilities.values()
    )


def multiclass_brier(probabilities: Mapping[str, float], correct: str) -> float:
    """Multiclass Brier loss: 0 is perfect, 2 is all mass on one wrong class."""
    return 1 - brier_skill(probabilities, correct)


def top_1_credit(probabilities: Mapping[str, float], correct: str) -> float:
    """Top-1 credit with a uniform tie-break among the highest-probability options."""
    best = max(probabilities.values())
    return 1 / sum(p == best for p in probabilities.values()) if probabilities[correct] == best else 0.


def mean_top_1_accuracy(dimensions: Sequence[Mapping]) -> float:
    """Mean tie-aware top-1 credit across the scored claims of one forecast."""
    return fmean(top_1_credit(claim["marginal"], claim["truth"]) for claim in dimensions)


def infogain(
    unconditional_logprob: float, conditional_logprob: float
) -> float:
    return conditional_logprob - unconditional_logprob
