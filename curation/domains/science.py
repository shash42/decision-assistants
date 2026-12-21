"""Science rules and evidence for the four data generation stages."""

import json
from typing import Any, Mapping, Sequence

from curation.parsing import unescape_newlines
from curation.sources.domains.science import paper_prompt_json

from ..parsing import parse_final_json_object, repair_missing_json_closers
from ..prompt_format import format_criteria

from ..question_verifier import earlier_question_stems, review_question_json, verification_output
from ..question_writer import MAX_OPEN_QUESTIONS, QUESTION_RULES

MULTIPLE_PLAUSIBLE = "multiple_plausible"
MAIN_CLAIM = "multiple_plausible_main_claim"
NO_REASONING = "multiple_plausible_no_reasoning"
DEFAULT_SCIENCE_VARIANT = MULTIPLE_PLAUSIBLE
DEFAULT_MAX_QUESTIONS = MAX_OPEN_QUESTIONS

SCIENCE_VOICE = "Write from the researchers' perspective before they knew the results. Use first-person plural ('we') when describing what they set up. Name the methods and conditions neutrally rather than calling one 'our method'."

# 1. Open question writer
SCIENCE_REACHABILITY = {
    MULTIPLE_PLAUSIBLE: "Let each step follow from the last until it reaches the answer at the granularity asked.",
    MAIN_CLAIM: "Use the setup to argue for the answer's main claim. You need not reach every detail of the answer or rule out the competing outcome.",
    NO_REASONING: "Check that a careful expert could argue for the answer's main claim. Drop it if it hinges on a difference within noise.",
}


def build_science_questions(
    paper: Mapping[str, Any],
    *,
    max_questions: int = DEFAULT_MAX_QUESTIONS,
    variant: str = DEFAULT_SCIENCE_VARIANT,
) -> list[dict[str, str]]:
    if not isinstance(paper.get("content"), str) or not paper["content"].strip():
        raise ValueError("paper['content'] must be a nonempty string.")
    if max_questions < 1:
        raise ValueError("max_questions must be at least 1.")

    criteria = format_criteria(science_criteria(variant))
    paper_source = paper_prompt_json(paper)
    fields = ["title", "question", "answer", "evidence", "alternative", "alternative_reasoning"]
    reachability = SCIENCE_REACHABILITY[variant]
    if science_variant_writes_reasoning(variant):
        fields.insert(3, "reasoning")
        reachability = f"""- "reasoning": in two to five sentences, show how a careful domain expert could have argued for the answer before the results existed. {reachability}
- Use only premises stated in the background or general knowledge available before the paper. Do not use the paper's results, numbers from the results, or the authors' hindsight. If a naive prediction would differ, say what it would be and what in the setup overturns it.
- Recheck the argument with the results set aside. If it loses a premise it needs, add the missing setup detail only if the paper describes it and it gives away no result. Otherwise drop the question. Drop it too if the outcome being argued for hinges on a difference within noise."""
    schema = {"background": "...", "questions": [dict.fromkeys(fields, "...")]}

    prompt = f"""Write open-ended questions about the results of experiments in this paper. Separate what the researchers set up from what they found. A grader will use your reference answer to judge the forecaster's prediction.

{QUESTION_RULES}

{SCIENCE_VOICE}
Write the reference answer and evidence in neutral third person. Leave any direct quotations as written.

**1. Select results**
Read the whole paper and collect experiments with reported results. Include main comparisons and secondary experiments, such as ablations, sensitivity analyses, human studies and measurements of efficiency. Note what varied, what was held fixed, what was measured, and the result. Skip theory, prior work's results, and planned experiments.

Keep results for which a careful domain expert could make a sound case for both the reported and competing outcomes from the setup and general knowledge. Reject results that only one line of reasoning supports, or whose supposed alternative depends on a strawman or a misreading of the setup. The correct outcome vs alternative reasoning should depend on something the background can describe, not on undisclosed implementation details or differences within error bars.

**2. Write the background**
Describe what was known before the results were available. Use headings or labels by experiment or task. Include the hypothesis or research question, what was studied, the conditions and baselines and how they work, what was controlled, the procedure and key settings, and sample sizes. Define what each metric measures and which direction is better. Describe the paper's own methods by how they work, as neutrally as the baselines. This must be enough for a domain expert who has not read the paper.

**3. Write the questions and answers**
- "title": a short, neutral label for review, naming the experiment without suggesting its result or how hard it was to predict. It is not part of the question.
- "question": briefly restate the relevant conditions, data and metric, then ask what will happen in the future or hypothetical tense. Say what kind of outcome to predict without asking for exact numbers.
- "answer": state the reported outcome in one to three plain sentences. Include exceptions and caveats such as differences that were not significant. Do not add exact numbers beyond the coarse magnitude asked for, or explain why it happened.
- "evidence": quote or closely paraphrase the paper's results, including the numbers a reviewer needs to verify the answer. Put any explanation from the authors here, not in the answer.
- "alternative": one or two sentences at the same level of detail as the answer. A grader who has the reference answer must be able to mark it wrong.
- "alternative_reasoning": two to four sentences arguing for the alternative. Use only the background and general knowledge available before the paper. Each step should follow from the last.

Cover distinct findings, from the most central to secondary ones.

**4. Check each sample**
- Check the alternative and its reasoning without using the results. Drop or replace the question if the setup rules out the alternative or an expert would not take the argument seriously.
{reachability}
- Write down three predictions a reasonable expert might give. If the answer does not let a grader judge each one unambiguously, tighten the question's scope or level of detail. Drop any question that still fails a check.

Rubric
{criteria}

Write 0 to {max_questions} questions. If no reported empirical result qualifies, return an empty background and an empty questions list.

Paper:
{paper_source}

Return strict JSON only in this schema:
{json.dumps(schema)}
"""
    return [{"role": "user", "content": prompt}]


def parse_generation_envelope(
    raw_text: str,
    *,
    max_questions: int | None = None,
) -> tuple[str, list[Any], bool]:
    """Return ``(background, raw_questions, repaired)`` from either format's response.

    An empty background with an empty question list is a valid "no sample"
    response; otherwise the background must be nonempty.
    """
    try:
        data = parse_final_json_object(raw_text, "questions")
        repaired = False
    except ValueError as original_error:
        # A generation cut off at the token limit, or ending in a stray token,
        # is otherwise a whole paper lost over a missing brace.
        repaired_text = repair_missing_json_closers(raw_text, "background")
        if repaired_text is None:
            raise original_error
        data = json.loads(repaired_text)
        repaired = True
    background = data.get("background")
    questions = data.get("questions")
    if not isinstance(background, str):
        raise ValueError("Expected 'background' to be a string.")
    background = unescape_newlines(background).strip()
    if not isinstance(questions, list):
        raise ValueError("Expected 'questions' to be a list.")
    if max_questions is not None and len(questions) > max_questions:
        raise ValueError(f"Expected at most {max_questions} questions.")
    if questions and not background:
        raise ValueError("'background' must be nonempty when questions are present.")
    return background, questions, repaired


def parse_open_extraction_response(
    raw_text: str,
    *,
    max_questions: int | None = None,
    reasoning: bool = True,
) -> dict[str, Any]:
    """Return ``{"background": str, "questions": [...]}`` for the open-ended format.

    Every question must carry a title, stem, free-text ground-truth answer,
    the reasoning that reaches it from the background, and evidence. A response in the multiple-choice format is rejected rather
    than silently losing its options. ``alternative`` and ``alternative_reasoning`` (the competing outcome and its route,
    written under the multiple-plausible prompt) are kept when present and nonempty; the verifier reads them, predictors
    never do. Without them, the multiple-plausible verifier fails criterion 5. With ``reasoning=False`` (the
    ``multiple_plausible_no_reasoning`` prompt) no "reasoning" field is required, and one written anyway is dropped so the
    verifier sees exactly what the prompt asked for.
    """
    background, questions, repaired = parse_generation_envelope(raw_text, max_questions=max_questions)
    parsed = []
    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            raise ValueError(f"questions[{index}] must be an object.")
        if "options" in item:
            raise ValueError(f"questions[{index}] has options; open-ended questions must not.")
        required = ("title", "question", "answer", "reasoning", "evidence") if reasoning else ("title", "question", "answer", "evidence")
        for field in required:
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"questions[{index}].{field} must be a nonempty string.")
        question = {
            "title": item["title"].strip(),
            "question": unescape_newlines(item["question"]).strip(),
            "answer": unescape_newlines(item["answer"]).strip(),
            "reasoning": unescape_newlines(item["reasoning"]).strip() if reasoning else None,
            "evidence": item["evidence"].strip(),
        }
        if not reasoning:
            del question["reasoning"]
        parsed.append(question)
        for field in ("alternative", "alternative_reasoning"):
            if isinstance(item.get(field), str) and item[field].strip():
                parsed[-1][field] = unescape_newlines(item[field]).strip()
    return {"background": background, "questions": parsed, "repaired": repaired}


# 2. Open question verifier and prompt variants
PLAUSIBLE_CRITERION = (
    "Two plausible outcomes",
    "A domain expert should be able to make a case for the reported outcome and for at least one different outcome "
    "using the background and what was generally known in the field before the paper. The two need not be equally "
    "likely, but they must disagree on what the question asks. An alternative does not count if it ignores a stated "
    "condition or depends on an assumption the reader has no basis for making.",
)

SCIENCE_CRITERIA = (
    (
        "No results leakage",
        "The background and question should contain only setup information that was fixed before the results were "
        "known. Describe methods by what they do without implying how well they performed.",
    ),
    (
        "Grounded in the source",
        "The paper must support the factual claims in the background, question and answer. Do not turn a mixed "
        "result or a difference that was not statistically significant into a clear effect.",
    ),
    (
        "Self-contained",
        "An expert who has not read the paper should have the information needed to answer the question. A standard "
        "acronym can stand on its own. A reference to a method defined only in the paper cannot if the reader needs "
        "to know how it works.",
    ),
    (
        "Empirical, realized outcome",
        "Ask what the paper's own experiment found rather than what the authors made of it. A proof, a finding "
        "cited from another paper or a proposed experiment does not count.",
    ),
    PLAUSIBLE_CRITERION,
    (
        "Neutral, open framing",
        "Do not offer candidate answers or word the question as though the result were known. Asking how much A "
        "improves on B assumes an improvement. Asking whether the effect holds on every dataset can hint at an "
        "exception unless the design makes that a natural question. A yes/no question is fine if the wording leaves "
        "both answers open.",
    ),
    (
        "Scoped by the setup, not by the result",
        "Would the question cover the same conditions if the result had been unremarkable? Ask about the full sweep "
        "or set of conditions studied together. If the design justifies a narrower question, make that reason clear. "
        "Do not single out the two highest settings just because that is where the effect appeared.",
    ),
    (
        "Well-posed and resolvable",
        "Specify the comparison and how precise the prediction should be. An ordering or rough magnitude is fine. "
        "Do not ask for exact numbers. The conditions, data and metric should be clear enough that a grader with the "
        "reference answer can decide whether a reasonable prediction is right.",
    ),
    (
        "Ground truth answers the question",
        "Give a definite answer at the level of detail the question asks for. Keep qualifications that change the answer, "
        "such as a dataset where the ordering reverses. Leave out unrelated findings and explanations of why the result occurred.",
    ),
    (
        "Reachable by reasoning",
        "The 'reasoning' field must support the full answer at the level of detail the question asks for. "
        "Check that each step follows from the setup or what an expert could have known before the paper. The case "
        "cannot rely on the paper's results or on an implementation detail missing from the background. A difference "
        "the paper cannot distinguish from noise is not a suitable target.",
    ),
    (
        "Not asked already",
        "Compare this question only with the earlier questions in the set. Reject it if an earlier question turns on "
        "the same finding, even if it is worded differently. Two questions about one experiment are fine if the "
        "findings could have differed independently.",
    ),
)

MAIN_CLAIM_REACHABLE_CRITERION = (
    "Reachable by reasoning",
    "Judge only the main claim of the answer. The 'reasoning' field must make a case for that claim from the setup "
    "and what an expert could have known before the paper. It need not explain every exception or rule out the "
    "alternative. Reject an argument that depends on the paper's results or on hindsight. Reject the main claim if "
    "the paper cannot distinguish it from noise.",
)
NO_REASONING_REACHABLE_CRITERION = (
    "Reachable by reasoning",
    "Judge only the main claim of the answer. Could an expert make a case for it from the setup and what the field "
    "knew before the paper? The case need not rule out the alternative. Reject a claim that depends on a missing "
    "implementation detail or a difference the paper cannot distinguish from noise.",
)


def _replace_criteria(criteria: tuple, *replacements: tuple[str, str]) -> tuple:
    by_name = {name: (name, text) for name, text in replacements}
    return tuple(by_name.get(name, (name, text)) for name, text in criteria)


MAIN_CLAIM_SCIENCE_CRITERIA = _replace_criteria(SCIENCE_CRITERIA, MAIN_CLAIM_REACHABLE_CRITERION)
NO_REASONING_SCIENCE_CRITERIA = _replace_criteria(SCIENCE_CRITERIA, NO_REASONING_REACHABLE_CRITERION)

SCIENCE_VARIANTS = {MULTIPLE_PLAUSIBLE: SCIENCE_CRITERIA,
                    MAIN_CLAIM: MAIN_CLAIM_SCIENCE_CRITERIA, NO_REASONING: NO_REASONING_SCIENCE_CRITERIA}


def science_variant_writes_reasoning(variant: str) -> bool:
    """Whether the generator writes a "reasoning" field under this variant (the parser then requires it)."""
    return variant != NO_REASONING


def science_criteria(variant: str = DEFAULT_SCIENCE_VARIANT) -> tuple[tuple[str, str], ...]:
    """The criteria a prompt variant generates and verifies against."""
    if variant not in SCIENCE_VARIANTS:
        raise ValueError(f"Unknown open prompt variant {variant!r}; choose from {sorted(SCIENCE_VARIANTS)}.")
    return SCIENCE_VARIANTS[variant]


SCIENCE_CRITERION_NUMBERS = {name: number for number, (name, _) in enumerate(SCIENCE_CRITERIA, start=1)}
SCIENCE_PLAUSIBILITY_CRITERION = SCIENCE_CRITERION_NUMBERS[PLAUSIBLE_CRITERION[0]]
SCIENCE_SCOPE_CRITERION = SCIENCE_CRITERION_NUMBERS["Scoped by the setup, not by the result"]
SCIENCE_REACHABLE_CRITERION = SCIENCE_CRITERION_NUMBERS["Reachable by reasoning"]
# Graded strictly by the verifier: the three that decide whether a question is a
# prediction problem at all, rather than one whose answer is legible from the
# way it is asked.
SCIENCE_STRICT_CRITERIA = (SCIENCE_PLAUSIBILITY_CRITERION, SCIENCE_SCOPE_CRITERION, SCIENCE_REACHABLE_CRITERION)


def science_question_review_json(question: Mapping[str, Any]) -> str:
    """Serialize one open-ended question for review, ground truth, reasoning and evidence included.

    The competing outcome and its route (``alternative``, ``alternative_reasoning``) are included when
    the generator wrote them (multiple-plausible variant); predictors never see them.
    """
    keys = ("title", "question", "answer", "reasoning", "evidence", "alternative", "alternative_reasoning")
    return review_question_json(question, keys)


def earlier_questions_text(index: int, questions: Sequence[Mapping[str, Any]]) -> str:
    """The stems of the questions that precede this one, for the duplication check.

    Only the stems: the verifier needs to see what was already asked, not the
    answers to it. Judging against earlier questions alone means a duplicated
    pair loses its second question and keeps its first, rather than both
    failing.
    """
    stems = earlier_question_stems(index, questions)
    if not stems:
        return "This is the first question in its set, so no earlier question can have asked the same thing."
    listed = "\n".join(f"{number}. {stem}" for number, stem in enumerate(stems, start=1))
    return f"Earlier questions in the same set:\n{listed}"


def verify_science_question(
    paper: Mapping[str, Any],
    background: str,
    question: Mapping[str, Any],
    *,
    index: int = 0,
    questions: Sequence[Mapping[str, Any]] = (),
    variant: str = DEFAULT_SCIENCE_VARIANT,
) -> list[dict[str, str]]:
    """Build the verifier prompt: grade one open-ended question against every criterion.

    The verifier sees the ground-truth answer, the reasoning stub, and the
    evidence, since it has to judge whether the answer is faithful to the paper
    and answers what was asked, and whether the reasoning reaches it from the
    background without using any result. It also sees the stems of the earlier
    questions in the set, so it can tell whether this one repeats an earlier.
    """
    notes = {
        "Grounded in the source": " Find the result in the paper rather than relying on the supplied evidence field.",
        PLAUSIBLE_CRITERION[0]: " Check that 'alternative_reasoning' supports the stated alternative. If it does not, "
        "you can still pass this check by explaining a different plausible outcome and the case for it.",
        "Scoped by the setup, not by the result": " If the scope is wrong, identify what should change.",
    }
    if science_variant_writes_reasoning(variant):
        notes["Reachable by reasoning"] = " Assess the supplied argument as written. Do not substitute your own."
    criteria = tuple((name, text + notes.get(name, "")) for name, text in science_criteria(variant))
    strict = ", ".join(str(number) for number in SCIENCE_STRICT_CRITERIA[:-1]) + f" and {SCIENCE_STRICT_CRITERIA[-1]}"
    prompt = f"""
Check the question and its reference answer against the paper. The forecaster sees only the background and the question. Review the parts of the background that matter for this question.

Apply criteria {strict} strictly. For the other criteria, flag a defect if it could affect the prediction or its grading.

{format_criteria(criteria)}

Paper:
{paper_prompt_json(paper)}

Background written for the question set:
{background.strip()}

Question under review:
{science_question_review_json(question)}

{earlier_questions_text(index, questions)}

{verification_output(criteria, strict=True)}
"""
    return [{"role": "user", "content": prompt}]


# 3. Blind MCQ writer
MCQ_INTRO = "The background describes how the researchers set up an experiment before they knew the results."
MCQ_WRITER = """- Ask what the researchers would want to know before seeing the results. Prefer results the paper is likely to establish.
- If the open-ended question covers multiple conditions, constructs or groups, ask about the pattern across them rather than writing one question per condition."""


# 4. MCQ verifier
MCQ_DEFECTS = {
    "reporting": "The question asks what the authors choose to discuss or call significant rather than what the experiment found.",
    "own_action": "This includes asking about a design or analysis choice rather than the result.",
    "presupposition": None,
    "unanswerable_option": None,
    "same_event": None,
    "out_of_scope": None,
    "overlapping_options": None,
    "reasoned_about": None,
}
