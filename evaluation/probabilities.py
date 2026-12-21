"""Read claim probabilities directly from a predictor's visible final answer."""

import math
import json
from collections.abc import Mapping, Sequence
from typing import Any

from evaluation.metrics import brier_skill, multiclass_brier
from curation.parsing import parse_final_json_object

def dimension_id(index):
    return f"C{index + 1}"


def level_letter(index):
    return "abcdefghij"[index]


PROMPT_VERSION = "claim_probabilities_direct_v6"
DIRECT_READER_INSTRUCTIONS = """Instructions:
1. Represent the beliefs expressed in the prediction. Do NOT make your own prediction, or judge whether the analyst is correct.
2. Use what the prediction states or directly implies, including its qualifications and uncertainty. For prose, interpret the confidence expressed in the wording and use that to assign probabilities as a human collaborator would interpret them.
3. If the prediction neither addresses a downstream question nor directly implies an answer, split the full probability mass equally across its listed options. With K options, assign 1/K to each, including any “none of the above,” “nothing happens,” or similar option.
4. For each downstream question, distribute all probability across the listed options. Their probabilities must sum to 1.
5. Return every downstream question and every listed option exactly once. Use each question’s ID (C1, C2, …) as its "claim" value. Use finite numbers between 0 and 1. You will be graded on a proper scoring rule (Brier skill score).

Return strict JSON only, with one entry per downstream question in order. Replace each <number> with a probability:
{schema}
"""

_DIRECT_READER_SETTINGS = {
    "science": "about the outcome of a scientific experiment, and a prediction made about the outcome",
    "news": "about the effects of an action or decision reported in the news, and a prediction made about those effects",
    "reddit": "a person asked about a decision they faced, described in their Reddit post, and a prediction made about what followed",
}


def _direct_reader_prompt(domain: str) -> str:
    background = "Background:\n{background}\n\n" if domain == "science" else ""
    return f"""I will provide you with a question {_DIRECT_READER_SETTINGS[domain]}. Based only on the given prediction, assign probabilities to the options of each downstream multiple-choice question below.

{background}Original effect question:
{{question}}

Prediction:
{{prediction}}

Downstream questions:
{{claims}}

""" + DIRECT_READER_INSTRUCTIONS


DIRECT_READER_PROMPTS = {domain: _direct_reader_prompt(domain) for domain in _DIRECT_READER_SETTINGS}
PROMPT = DIRECT_READER_PROMPTS["science"]


def claims_and_schema(dimensions: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    claims = "\n".join(
        f"{dimension_id(index)}. {dimension['claim']}\n"
        + "\n".join(f"    {level_letter(i)}) {level}" for i, level in enumerate(dimension["levels"]))
        for index, dimension in enumerate(dimensions)
    )
    entries = []
    for index, dimension in enumerate(dimensions):
        options = ", ".join(f'"{level_letter(i)}": <number>' for i in range(len(dimension["levels"])))
        entries.append(f'{{"claim": "{dimension_id(index)}", "probabilities": {{{options}}}}}')
    return claims, '{"claims": [' + ", ".join(entries) + "]}"


def build_probability_messages(
    question: str, prediction: str, dimensions: Sequence[Mapping[str, Any]], *, background: str,
    prompt: str = PROMPT, include_catch_all: bool = False,
) -> list[dict[str, str]]:
    """``prompt`` defaults to the paper wording; other domains pass their own with the same fields."""
    claims, schema = claims_and_schema(dimensions)
    return [{"role": "user", "content": prompt.format(
        background=background.strip(), question=question.strip(),
        prediction=prediction.strip(), claims=claims, schema=schema
    )}]


def build_forecast_reader_messages(domain, question, forecast, dimensions, *, background, include_catch_all=False):
    """Use the same direct reader wording in training and standalone evaluation."""
    return build_probability_messages(question, forecast, dimensions, background=background,
                                      prompt=DIRECT_READER_PROMPTS[domain], include_catch_all=include_catch_all)


def parse_probabilities(
    raw_text: str, dimensions: Sequence[Mapping[str, Any]], *, response_format: str = "claims", partial: bool = False,
    include_catch_all: bool = False,
) -> list[dict[str, float] | None]:
    """One distribution per claim. With ``partial``, the reply may leave claims out
    (none at all included); a left-out claim is ``None``."""
    if response_format not in ("claims", "probabilities"):
        raise ValueError("Unknown claim probability response format.")
    entries = parse_final_json_object(raw_text, response_format).get(response_format)
    if response_format == "probabilities" and isinstance(entries, dict):
        entries = [{"claim": claim, "probabilities": values} for claim, values in entries.items()]
    if not isinstance(entries, list) or (len(entries) > len(dimensions) if partial else len(entries) != len(dimensions)):
        raise ValueError("Expected exactly one probability distribution per claim.")
    by_id = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each claim must be an object.")
        key = entry.get("claim")
        if not isinstance(key, str) or key in by_id:
            raise ValueError("Claim IDs must be unique strings.")
        by_id[key] = entry.get("probabilities")
    ids = {dimension_id(i) for i in range(len(dimensions))}
    if (not set(by_id) <= ids) if partial else set(by_id) != ids:
        raise ValueError("The response must include every claim ID and no additional claims.")
    result: list[dict[str, float] | None] = []
    for index, dimension in enumerate(dimensions):
        if dimension_id(index) not in by_id:
            result.append(None)
            continue
        values = by_id[dimension_id(index)]
        letters = [level_letter(i) for i in range(len(dimension["levels"]))]
        if not isinstance(values, dict) or set(values) != set(letters):
            raise ValueError(f"{dimension_id(index)} must include every option letter exactly once.")
        numbers = [values[letter] for letter in letters]
        if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1 for p in numbers):
            raise ValueError("Probabilities must be finite numbers between 0 and 1.")
        total = math.fsum(numbers)
        if total > 1 + 1e-9:
            raise ValueError(f"{dimension_id(index)} probabilities must sum to at most 1.")
        result.append({level: float(p) for level, p in zip(dimension["levels"], numbers, strict=True)})
    return result


def score_probabilities(
    dimensions: Sequence[Mapping[str, Any]], probabilities: Sequence[Mapping[str, float]], *,
    include_catch_all: bool = False,
) -> dict[str, Any]:
    for dimension, marginal in zip(dimensions, probabilities, strict=True):
        if set(marginal) != set(dimension["levels"]):
            raise ValueError("Probabilities must cover exactly the named options.")
        if (
            any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1 for p in marginal.values())
            or math.fsum(marginal.values()) > 1 + 1e-9
        ):
            raise ValueError("Expected nonnegative finite probabilities summing to at most 1.")
    scored = [
        {**dimension, "marginal": dict(marginal), "p_truth": marginal[dimension["truth"]],
         "brier": multiclass_brier(marginal, dimension["truth"]),
         "brier_skill": brier_skill(marginal, dimension["truth"]),
         "unassigned_mass": max(0.0, 1 - math.fsum(marginal.values())),
         "uniform_brier_skill": 1 / len(dimension["levels"]),
         "uniform_brier": 1 - 1 / len(dimension["levels"])}
        for dimension, marginal in zip(dimensions, probabilities, strict=True)
    ]
    if not scored:
        raise ValueError("No claims available to score.")
    return {
        "dimensions": scored,
        "mean_brier_skill": sum(d["brier_skill"] for d in scored) / len(scored),
        "mean_uniform_brier_skill": sum(d["uniform_brier_skill"] for d in scored) / len(scored),
        "mean_unassigned_mass": sum(d["unassigned_mass"] for d in scored) / len(scored),
        "mean_brier": sum(d["brier"] for d in scored) / len(scored),
        "mean_uniform_brier": sum(d["uniform_brier"] for d in scored) / len(scored),
    }


def spread_brier_skill(scores: dict[str, Any]) -> float:
    """Distribute leftover mass uniformly per claim and return mean Brier skill."""
    skills = []
    for claim in scores["dimensions"]:
        marginal = claim["marginal"]
        mass = claim["unassigned_mass"] / len(marginal)
        skills.append(brier_skill({key: value + mass for key, value in marginal.items()}, claim["truth"]))
    scores["spread_brier_skill_by_claim"] = skills
    return sum(skills) / len(skills)


def rescaled(raw_text: str) -> tuple[str, int]:
    """The mapper's reply with every claim whose probabilities sum above 1 divided by that sum, and how many were.

    With "None of the above" on every claim the options are exhaustive, so a reply that sums above 1 is mis-scaled
    rather than meaningless; the shared parser rejects it, and the claim would drop out for every forecaster."""
    try:
        obj = parse_final_json_object(raw_text, "claims")
    except ValueError:
        return raw_text, 0
    count = 0
    for entry in obj.get("claims") or []:
        values = entry.get("probabilities") if isinstance(entry, dict) else None
        if isinstance(values, dict) and values and all(type(v) in (int, float) and v >= 0 for v in values.values()):
            total = sum(values.values())
            if total > 1:
                entry["probabilities"] = {k: v / total * (1 - 1e-12) for k, v in values.items()}
                count += 1
    return (json.dumps(obj), count) if count else (raw_text, 0)
