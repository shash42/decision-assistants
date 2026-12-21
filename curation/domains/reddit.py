"""Reddit rules and evidence for the four data generation stages."""

import json
from typing import Any, Mapping

from curation.parsing import parse_final_json_object
from curation.sources.domains.reddit import question_source
from curation.sources.domains.reddit import RedditUpdatePost

from ..question_verifier import (
    DECISION_LEAKAGE,
    DECISION_PLAUSIBILITY,
    DECISION_SCOPE,
    DECISION_VISIBILITY,
    NEUTRAL_FRAMING,
    decision_verifier_prompt,
    earlier_question_stems,
)
from ..question_writer import DECISION_QUESTION_FIELDS, MAX_OPEN_QUESTIONS, write_decision_question


# 1. Open question writer
REDDIT_WRITER_VERSION = "specific_questions_v16"
OUTCOME_RULE = (
    "First identify the distinct outcomes the sources document that the poster would have wanted to know about. "
    "Aim to write multiple questions that together cover the action's distinct consequential outcomes, "
    "one question per outcome. Before writing the questions, find identify the update says "
    "that answers each question and pose the questions accordingly. For e.g. ask separately about an immediate response and a later effect when the "
    "update reports both and answering one does not answer the other."
)

QUESTION_WRITER = """**Reddit posts**
- Write the situation, questions, and reference answers in the poster's first person. Use only what the title and original text establish about the situation before the poster acted, not the update. Do not use details from the updates or from a title that hint the outcome or make it easier to predict than the original post, and do not make up details yourself.
- Write each question as the poster would have asked it before acting.
- For the reference answer, use the updates provided later but do not include later events outside the outcome asked about.
- If the original text continues a missing earlier post, skip it."""


def build_reddit_questions(post: RedditUpdatePost) -> list[dict[str, str]]:
    schema = {"samples": [{"situation": "...", "questions": [dict.fromkeys(DECISION_QUESTION_FIELDS, "...")]}]}
    return write_decision_question(
        f"Write up to {MAX_OPEN_QUESTIONS} open-ended questions from the Reddit post below. Use one shared situation. "
        "Use the decision the original post asks about or describes and whose consequences the updates document.",
        QUESTION_WRITER, REDDIT_CRITERIA, "Post:", question_source(post), schema, outcome_rule=OUTCOME_RULE,
    )


def parse_reddit_questions(raw_text: str, *, post: RedditUpdatePost) -> list[dict[str, Any]]:
    """Validate the writer output and date each sample to the original post."""
    data = parse_final_json_object(raw_text, "samples")
    samples = data.get("samples")
    if set(data) != {"samples"} or not isinstance(samples, list) or len(samples) > 1:
        raise ValueError("Expected samples, a list of zero or one sample.")
    if not samples:
        return []
    if not question_source(post)["original_text"].strip():
        raise ValueError("No unedited original text remains; return an empty samples list.")
    sample = samples[0]
    if not isinstance(sample, dict) or set(sample) != {"situation", "questions"}:
        raise ValueError("Each sample has exactly situation and questions.")
    situation, questions = sample["situation"], sample["questions"]
    if not isinstance(situation, str) or not situation.strip():
        raise ValueError("situation must be a nonempty string.")
    if not isinstance(questions, list) or not 1 <= len(questions) <= MAX_OPEN_QUESTIONS:
        raise ValueError(f"questions must be a list of 1 to {MAX_OPEN_QUESTIONS}.")
    fields = DECISION_QUESTION_FIELDS
    for q in questions:
        if not isinstance(q, dict) or set(q) != set(fields) or not all(isinstance(q[k], str) and q[k].strip() for k in q):
            raise ValueError(f"Each question has exactly the nonempty fields {', '.join(fields)}.")
    return [{"decision_date": post.original_date, "situation": situation.strip(),
             "questions": [{k: q[k].strip() for k in fields} for q in questions]}]


# 2. Open question verifier
REDDIT_RUBRIC_VERSION = "reddit_question_rubric_v9"

REDDIT_CRITERIA = (
    ("Real decision",
     "The poster had a real choice worth weighing for its consequences over days or more. Use the decision raised "
     "in the original post, even if it had already been made by the time of posting. Describe the action as "
     "specifically as the post does."),
    ("No outcome leakage",
     "Use only what the poster knew before acting. Leave out the updates and title that give away the outcome. "
     + DECISION_LEAKAGE),
    ("Grounded in the post",
     "The post must confirm the facts in the situation, question and answer. Keep any qualifications the poster gives."),
    ("Self-contained",
     DECISION_VISIBILITY + " Name the action and ask in the poster's first person what will happen next."),
    ("Reported, forward-looking outcome",
     "The post must report what happened after the action. Finding out about an earlier event does not count, but "
     "an admission can count if it concedes the point the poster confronted the person about."),
    DECISION_PLAUSIBILITY,
    NEUTRAL_FRAMING,
    DECISION_SCOPE,
)


def verify_reddit_question(post: RedditUpdatePost, decision: Mapping[str, Any], index: int) -> list[dict[str, str]]:
    earlier = "\n".join(f"- {stem}" for stem in earlier_question_stems(index, decision["questions"])) or "(none)"
    extra = f"""

Earlier questions about the same decision:
{earlier}"""
    sources = f"Post:\n{json.dumps(question_source(post), ensure_ascii=False, indent=2)}"
    return decision_verifier_prompt(
        REDDIT_CRITERIA, sources, decision, index, extra, date_label="Original post date",
    )


# 3. Blind MCQ writer
MCQ_INTRO = "The situation describes a decision someone faced on Reddit."
MCQ_WRITER = """- Ask what someone in the poster's position would want to know before acting. Prefer effects the person's update would likely resolve."""


# 4. MCQ verifier
MCQ_DEFECTS = {
    "update": """The question asks what the update or replies will say, or uses the time the person writes or posts the update to define the outcome.
Do not flag other uses of the word "update".""",
    "own_action": None,
    "presupposition": None,
    "unanswerable_option": None,
    "overlapping_options": "Also flag two options that both fully fit the same response after applying the stem's time window and qualifiers.",
    "same_event": None,
    "out_of_scope": None,
    "reasoned_about": None,
}
