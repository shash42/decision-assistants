"""Stage 3. Write MCQs without seeing what happened."""

from __future__ import annotations

import datetime as dt

from curation.parsing import parse_final_json_object

from . import CATCH_ALL
from .domains import DOMAINS

MAX_CLAIMS = 8
OPTION_COUNT = (3, 7)

COMMON_WRITER_RULES = """- Ask about the the effects or results of an action or experiment, not whether or how it is carried out.
- Write every MCQ stem and option in third person, even if the source situation or open-ended question uses first person. Use the actor's name, a role such as "the poster", or "the researchers" as appropriate. Do not speak as the actor or the researchers.
- Keep each MCQ within the subject, outcome, and any time window of the open-ended question.
- Ask only about outcomes that a good answer to the open-ended question would help predict and choose between, and can be reasoned about in a response to the open-ended question.\x20
- The question should be phrased neutrally, not influenced by or hinting what actually happened.
- Do not leak information in the question beyond what is already provided in the situation description.
- the question wordings and info should make eventual resolution unambiguous, including whatever by date, source identification etc. necessary for that.
- Ask about a distinct outcome or aspect in each question, and keep the options focused on it. Don't ask different questions about outcomes that follow from the other questions."""
COMMON_OPTION_RULES = """For each claim question, list {low} to {high} named outcomes that someone who knows only this situation would weigh today. The options should satisfy:
- mutually exclusive. For e.g. if you use numeric or date ranges, write them so each value falls in exactly one
("less than 1%", "1% to under 3%", "3% or more"). It should not be possible for multiple options to be true at once, it should not be possible for them to co-occur especially when they talk about slightly different aspects. It may then help to create questions with atomic options.\x20
- symmetric in style and form, with no shortcuts that help guess the answer based on the question text or other options text looking odd one out.\x20
- short phrase of at most 15 words.\x20
- Do not use a premise or outcome in which the original action or experiment does not happen.
- Do not list "unknown" or "not reported" as outcomes. Such questions will be marked unresolved separately.
- Include a no-change outcome where plausible, and describe what no change would look like.
- If the named outcomes are not exhaustive, add "{catch_all}" as the last option."""


def claims_prompt(domain: str, date: str, question: str, others: list[str], resolution: str | None = None, *,
                  claim_count: str | None = None) -> str:
    """Write questions and options without outcome evidence. Older news rows may supply a shared cutoff."""
    rules = DOMAINS[domain]
    count = f" ({claim_count})" if claim_count is not None else ""
    situation = f"Situation and question:\n{question}"
    if others:
        sibling_scope = "the same paper" if domain == "science" else "the same action"
        situation += (f"\n\nWe score these other questions about {sibling_scope} separately. Do not cover the same outcomes:\n"
                      + "\n".join(f"- {other}" for other in others))

    domain_rules = rules.MCQ_WRITER
    if domain in ("news", "reddit"):
        domain_rules += "\n- Do not ask what the original actor chooses to do next."
    if claim_count is None:
        domain_rules += "\n- Aim for eight MCQs that satisfy all the rules and criteria mentioned, unless there are fewer distinct outcomes in scope."
    if domain != "news":
        domain_rules += "\n- Do not ask about status at a fixed later date."
    elif resolution:
        domain_rules += f" Do not set a cutoff later than {resolution}, the open-ended question's cutoff."

    cutoff_field = ', "forecast_cutoff": "YYYY-MM-DD"' if domain == "news" else ""
    option_rules = COMMON_OPTION_RULES.format(low=OPTION_COUNT[0], high=OPTION_COUNT[1], catch_all=CATCH_ALL)
    return f"""Today is {date}. {rules.MCQ_INTRO}

{situation}

Write multiple-choice questions about (parts of) the outcomes the open-ended question asks about{count}.

{COMMON_WRITER_RULES}
{domain_rules}

{option_rules}

For each MCQ, pick the two most closely competing options. In two or three sentences, name both and explain how a natural response to the original open-ended question would distinguish their likelihoods, and how a responder with only access to the situation and open-ended question would actually end up reasoning between them. Use only the given situation and open-ended question.

Return JSON only:
{{"claims": [{{"claim": "...", "options": ["...", "..."], "forecast_distinction": "..."{cutoff_field}}}]}}
"""


def parse_claims(text: str, max_claims: int = MAX_CLAIMS, *, forecast_date: str | None = None,
                 latest_cutoff: str | None = None) -> tuple[list[str], list[list[str]], list[str], list[dict]]:
    """Keep valid drafts and report the original position and reason for each rejected MCQ."""
    entries = parse_final_json_object(text, "claims")["claims"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= max_claims:
        raise ValueError(f"expected a claims list containing 1 to {max_claims} items")
    claims, options, distinctions, rejected = [], [], [], []
    low, high = OPTION_COUNT
    for i, entry in enumerate(entries, start=1):
        try:
            if not isinstance(entry, dict):
                raise ValueError("expected an MCQ object")
            claim, opts = entry.get("claim"), entry.get("options")
            if not isinstance(claim, str) or not claim.strip():
                raise ValueError("claim must be nonempty text")
            if not isinstance(opts, list):
                raise ValueError("options must be a list")
            if any(not isinstance(o, str) or not o.strip() for o in opts):
                raise ValueError("every option must be nonempty text")
            normalized = {o.strip().casefold() for o in opts}
            if len(normalized) != len(opts):
                raise ValueError("options must be distinct")
            named = [o for o in opts if o.strip().casefold() != CATCH_ALL.casefold()]
            if not low <= len(named) <= high:
                raise ValueError(f"expected {low} to {high} named options, got {len(named)}")
            if len(named) != len(opts):
                opts = [*named, CATCH_ALL]
            distinction = entry.get("forecast_distinction")
            if not isinstance(distinction, str) or not distinction.strip():
                raise ValueError("forecast_distinction must be nonempty text")
            if forecast_date:
                cutoff = entry.get("forecast_cutoff")
                try:
                    when = dt.date.fromisoformat(cutoff)
                except (TypeError, ValueError):
                    raise ValueError("forecast_cutoff must be a YYYY-MM-DD date") from None
                if when.isoformat() != cutoff:
                    raise ValueError("forecast_cutoff must be a YYYY-MM-DD date")
                if cutoff < forecast_date:
                    raise ValueError(f"forecast_cutoff is before the decision date {forecast_date}")
                if latest_cutoff and cutoff > latest_cutoff:
                    raise ValueError(f"forecast_cutoff exceeds the open question's cutoff {latest_cutoff}")
                claim = f"{claim.strip()} (Forecast cutoff: {cutoff})"
        except ValueError as exc:
            rejected.append({"index": i, "reason": str(exc)})
            continue
        claims.append(claim)
        options.append(opts)
        distinctions.append(distinction.strip())
    if not claims:
        reasons = "; ".join(f"Q{r['index']}: {r['reason']}" for r in rejected)
        raise ValueError(f"No valid MCQs. {reasons}")
    return claims, options, distinctions, rejected
