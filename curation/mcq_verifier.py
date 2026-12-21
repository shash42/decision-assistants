"""Stage 4. Check the MCQs and resolve them against sources."""

from __future__ import annotations

from datetime import date

from curation.parsing import parse_final_json_object

from .domains import DOMAINS
from . import CATCH_ALL

AUDIT_VERSION = "claim_audit_v47"

COMMON_DEFECTS = {
    "own_action": "The MCQ asks whether or how the original action or experiment is carried out.",
    "presupposition": """The wording assumes a particular outcome. Flag past-tense wording if it rules out an answer.
Assume the original action or experiment went ahead as described.""",
    "unanswerable_option": """An option says the outcome is unknown or not described, or that the original action or experiment did not take place. No change, no response, no difference and non-occurrence of a consequence are valid outcomes.""",
    "same_event": """Among MCQs whose answers are obviously implied by answers to other MCQs, keep only one such and flag the rest. Keep the one that implies the others and is most likely to be kept anyway (doesnt violate any other requirements). Be careful that the MCQs you flag are truly duplicates and are essentially testing the same thing, i.e. goal is to flag roughly paraphrased MCQs.
Compare the full sets of options, not just the keyed answers. If an option in the MCQ you’d keep still leaves two plausible answers to the other MCQ, don’t flag""",
    "out_of_scope": "The MCQ asks about a subject, outcome, or time window outside the open-ended question's scope. A narrower aspect within that scope is fine.",
    "reasoned_about": "Flag if the MCQ cannot be reasoned about or predicted by (i.e. its options separated by) a natural, good response to the open-ended question.",
    "overlapping_options": """One option contains another, or the same boundary value fits two numeric ranges.
Do not flag options just because they overlap only in a mixed result or the boundary requires judgment.""",
}
DECISION_DEFECTS = {**COMMON_DEFECTS, "own_action": COMMON_DEFECTS["own_action"] +
    " Also flag what the same person or organization chooses to do next. Its okay if its a different party's action as long as its an effect of the action taken by the original actor in the open-ended question."}


def defect_types(domain: str) -> tuple[str, ...]:
    return tuple(DOMAINS[domain].MCQ_DEFECTS)


def defect_rules(domain: str) -> list[tuple[str, str]]:
    shared = COMMON_DEFECTS if domain == "science" else DECISION_DEFECTS
    return [(name, " ".join(text for text in (shared.get(name), addition) if text))
            for name, addition in DOMAINS[domain].MCQ_DEFECTS.items()]


def label_rules(domain: str) -> str:
    return f"""- An option is correct only if the sources confirm or imply every detail in it.
- Uncertain, unconfirmed, speculative outcomes and suggestions don't count as ground truth resolutions.
- Do not make any assumptions about the effects / facts beyond the level of specificity already mentioned in sources.
- Mark "{CATCH_ALL}" as ground truth only if it is listed and the evidence rules out every other named option. Direct contradictions and clear implications count, even if the evidence does not establish exactly what happened. If no named option is supported but not all are ruled out, return "answers": [].
- If the sources confirm that the outcome in question didn't happen or nothing changed, choose the matching option, such as "Neither" or "No change".
- If the sources are silent or don't unambiguously confirm one of the options, leave the MCQ unresolved with "answers": []."""


# Seven written options plus the catch-all.
LABEL_LETTERS = "abcdefgh"


def audit_label_prompt(domain: str, question: str, answer: str, claims: list[str], options: list[list[str]], *,
                       sources: str = "", search_by: str | None = None) -> str:
    """Flag defects and propose ground truth options for the whole MCQ set.

    The defects are judged from the claims alone, but this call sees the answer to assign keys."""
    defects = "\n".join(f'- "{name}": {text}' for name, text in defect_rules(domain))
    listed = "\n".join(f"Q{i}. {claim}\n" + "\n".join(f"    {LABEL_LETTERS[j]}) {o}" for j, o in enumerate(opts))
                       for i, (claim, opts) in enumerate(zip(claims, options, strict=True), start=1))
    option_note = "\n" + DOMAINS["news"].MCQ_OPTION_REPAIRS if domain == "news" else ""
    evidence = f"Reference answer to the open-ended question:\n{answer}\n\n"
    if sources:
        evidence += f"Sources:\n{sources}\n\n"
    if domain == "news":
        window = f" Do not extend the open-ended question's cutoff beyond {search_by}." if search_by else ""
        key_instruction = DOMAINS["news"].NEWS_RESOLUTION_RULES.format(window=window)
        citation_field = ', "citation": "https://...", "resolution_date": "YYYY-MM-DD", "depends_on_non_event": false'
    else:
        key_instruction = "Use the reference answer, the sources below if supplied, and the situation."
        citation_field = ""
    return f"""The MCQ writer did not see the outcome.

1. Check for the defects below. Use the situation, the open-ended question and the MCQs. Do not use the reference answer or outcome sources for these checks.

{defects}

2. List all supported options, even if several fit. Give their letters even when the MCQ has a defect. {key_instruction}

{label_rules(domain)}

3. Update the reference answer after resolving the MCQs. Add only facts from the sources that settle MCQs with one supported option and no remaining defects.
Stick to the open-ended question and preserve qualifications from the sources. Correct the original answer if the sources contradict it.
Return the full updated answer, not just the changes. If nothing needs to change, return the original.

Situation and open-ended question:
{question}

{evidence}MCQs:
{listed}

Return JSON only. Give one entry per MCQ, in order:
{{"claims": [{{"defects": [{{"type": "{defect_types(domain)[0]}", "reason": "..."}}], "answers": ["a"]{citation_field}}}], "updated_reference_answer": "..."}}
Use "defects": [] for an MCQ with none and "answers": [] when the MCQ cannot be resolved unambiguously. Give each supported option its own letter, for example "answers": ["a", "b"].{option_note}
"""


def parse_audit_labels(text: str, domain: str, options: list[list[str]], *,
                       search_urls: set[str] | None = None, forecast_date: str | None = None,
                       reference_answer: str | None = None) -> tuple[list[list[dict[str, str]]], list[list[str]], list[str | None], str]:
    """Keep individually valid judgments when the reply aligns with the draft list."""
    data = parse_final_json_object(text, "claims")
    entries = data["claims"]
    if not isinstance(entries, list) or len(entries) != len(options):
        raise ValueError(f"expected {len(options)} claim entries in draft order")
    types = defect_types(domain)
    out, supported, resolution_dates, rejected = [], [], [], []
    for i, (entry, opts) in enumerate(zip(entries, options, strict=True), start=1):
        try:
            flags, matches, day = parse_audit_mcq(entry, opts, types, search_urls, forecast_date)
        except ValueError as exc:
            reason = f"Q{i}: {exc}"
            rejected.append(reason)
            flags, matches, day = [{"type": "invalid_reply", "reason": reason}], [], None
        out.append(flags)
        supported.append(matches)
        if domain == "news":
            resolution_dates.append(day)
    if len(rejected) == len(options):
        raise ValueError("No valid MCQ audits. " + "; ".join(rejected))
    answer = data.get("updated_reference_answer")
    if not isinstance(answer, str) or not answer.strip():
        answer = next((v for k, v in data.items() if k.strip() == "updated_reference_answer"), None)
    if reference_answer is not None and (rejected or not isinstance(answer, str) or not answer.strip()):
        answer = reference_answer
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Expected the full updated_reference_answer.")
    return out, supported, resolution_dates, answer.strip()


def parse_audit_mcq(entry, opts, types, search_urls, forecast_date):
    defects = entry.get("defects") if isinstance(entry, dict) else None
    if not isinstance(defects, list) or not all(isinstance(d, dict) and d.get("type") in types and isinstance(d.get("reason"), str) for d in defects):
        raise ValueError(f"each entry needs a defects list with types from {types} and a reason")
    valid_letters = set(LABEL_LETTERS[:len(opts)])
    answers = entry.get("answers")
    if not isinstance(answers, list) or not all(isinstance(value, str) for value in answers):
        raise ValueError("answers must be a list of option letters")
    letters = "".join(value.strip().lower() for value in answers)
    if not set(letters) <= valid_letters:
        raise ValueError(f"answers {letters!r} must be a list of option letters")
    matches = list(dict.fromkeys(opts[LABEL_LETTERS.index(letter)] for letter in letters))
    citation = entry.get("citation")
    if search_urls is not None and len(matches) == 1 and (not isinstance(citation, str) or citation not in search_urls):
        matches = []
    day = entry.get("resolution_date") if len(matches) == 1 else None
    try:
        iso = date.fromisoformat(day).isoformat() if isinstance(day, str) else None
    except ValueError:
        iso = None
    day = iso if iso == day else None
    if forecast_date and day and day >= forecast_date and type(entry.get("depends_on_non_event")) is not bool:
        raise ValueError("needs a boolean depends_on_non_event for a resolved News MCQ")
    flags = []
    for defect in defects:
        flag = {"type": defect["type"], "reason": defect["reason"]}
        option = defect.get("option")
        if isinstance(option, str) and (letter := option.strip().lower()) in valid_letters:
            flag["option"] = letter
        flags.append(flag)
    return flags, matches, day
