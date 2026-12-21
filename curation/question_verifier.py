"""Stage 2. Shared rubric rules, output format, and response parsing."""

import json
from typing import Any, Mapping, Sequence

from .parsing import parse_final_json_object, parse_verification_response
from .prompt_format import format_criteria, verification_schema
from .question_writer import DECISION_QUESTION_FIELDS

DECISION_LEAKAGE = "Leave out details included only to hint at the answer or set up the question."
DECISION_VISIBILITY = "The forecaster sees only the situation and this question."
DECISION_PLAUSIBILITY = (
    "Multiple plausible outcomes",
    "Someone using only the situation and what was generally known at the time should be able to make a case for "
    "the reported outcome and for a materially different outcome. If the proposed alternative is weak but there is a "
    "plausible one, name it and pass this check.",
)
NEUTRAL_FRAMING = (
    "Neutral framing",
    "Ask about the effect without assuming its direction or even that anything changed. For example, asking when "
    "someone will agree assumes that they do.",
)
DECISION_SCOPE = (
    "Scoped by the decision",
    "This should be a question the decision-maker could reasonably have asked before acting. A narrow question is "
    "fine if the decision gave the actor a reason to consider that person, consequence or time window at the time.",
)
ANSWER_MATCH = (
    "Answer answers the question",
    "Give a definite answer to what was asked. Keep qualifications that affect the answer and leave out unrelated details.",
)


def review_question_json(question: Mapping[str, Any], fields: tuple[str, ...]) -> str:
    return json.dumps({key: question[key] for key in fields if key in question}, ensure_ascii=False, indent=2)


def earlier_question_stems(index: int, questions: Sequence[Mapping[str, Any]]) -> list[str]:
    return [question["question"].strip() for question in questions[:index]]


def verification_output(criteria: tuple, *, strict: bool = False) -> str:
    instruction = "Return strict JSON only in this schema:" if strict else "Return JSON only:"
    return f"In the final JSON, for every criterion state whether it is satisfied (1) or not (0), with your explanation.\n\n{instruction}\n{verification_schema(criteria)}"


def rubric_verdict(raw_text: str, criteria: tuple) -> tuple[list[dict], list[dict]]:
    violations, _ = parse_verification_response(raw_text, criteria)
    return violations, parse_final_json_object(raw_text, "criteria")["criteria"]


def decision_verifier_prompt(
    criteria: tuple, sources: str, decision: Mapping[str, Any],
    index: int, extra: str = "", *, date_label: str = "Decision date",
) -> list[dict[str, str]]:
    question = decision["questions"][index]
    return [{"role": "user", "content": f"""Check the question and its reference answer against the sources below.

{format_criteria(criteria)}

{sources}

{date_label}: {decision["decision_date"]}

Situation:
{decision["situation"].strip()}

Question under review:
{review_question_json(question, DECISION_QUESTION_FIELDS)}{extra}

{verification_output(criteria)}
"""}]
