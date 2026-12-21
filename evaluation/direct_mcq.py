"""Predict downstream probabilities directly, without a forecast or reader."""

from evaluation.probabilities import claims_and_schema, parse_probabilities, score_probabilities, spread_brier_skill

_SETTINGS = {
    "science": "about the outcome of a scientific experiment",
    "news": "about the effects of an action or decision reported in the news",
    "reddit": "a person asked about a decision they faced, described in their Reddit post",
}

PROMPT = """Today is {decision_date}.
I will provide you with a question {setting}. Do not question the premise, assume it is true, and report your calibrated probabilities for the options of each downstream multiple-choice question below.

{context}Original effect question:
{question}

Downstream questions:
{claims}

Instructions:
1. Use your own knowledge and reasoning to estimate the probability of each option.
2. For each downstream question, distribute all probability across the listed options. Their probabilities must sum to 1.
3. Return every downstream question and every listed option exactly once. Use each question’s ID (C1, C2, …) as its "claim" value. Use finite numbers between 0 and 1. You will be graded on a proper scoring rule (Brier skill score).

Return strict JSON only, with one entry per downstream question in order. Replace each <number> with a probability:
{schema}
"""


def messages(case):
    domain = case["domain"]
    decision_date = case["decision_date"].strip()
    background = case["background"].strip()
    heading = "Background:" if domain == "science" else f"Situation as of {decision_date}:"
    context = f"{heading}\n{background}\n\n" if background else ""
    claims, schema = claims_and_schema(case["dimensions"])
    return [{"role": "user", "content": PROMPT.format(
        decision_date=decision_date, setting=_SETTINGS[domain], context=context,
        question=case["question"].strip(), claims=claims, schema=schema,
    )}]


async def evaluate(case, response, *, train=False, spread_unassigned=False):
    dimensions = case["dimensions"]
    probabilities = parse_probabilities(response, dimensions, include_catch_all=True)
    scores = score_probabilities(dimensions, probabilities, include_catch_all=True)
    brier = spread_brier_skill(scores) if spread_unassigned else scores["mean_brier_skill"]
    return {"score": brier, "reward": brier, "metrics": {"brier_skill": brier}, "scores": scores}
