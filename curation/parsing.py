"""Shared parsing for model JSON and rubric responses."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

from .prompt_format import Criteria


def parse_final_json_object(raw_text: str, expected_key: str) -> dict:
    decoder = json.JSONDecoder()
    payloads = []
    for match in re.finditer(r"{", raw_text):
        try:
            payload, _ = decoder.raw_decode(raw_text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and expected_key in payload:
            payloads.append(payload)
    if not payloads:
        raise ValueError("Expected a JSON object.")
    return payloads[-1]


def parse_decision_date(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    for date_format in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(value.strip(), date_format).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def repair_missing_json_closers(raw_text: str, key: str = "criteria") -> str | None:
    """Close only structurally complete JSON truncated at end-of-output.

    ``key`` is the field the object must open with, which is what identifies
    the payload among any prose around it. A response cut off mid-generation
    sometimes ends in a stray token rather than cleanly at a delimiter, so
    trailing junk after the last delimiter is dropped before closing.
    """
    starts = list(re.finditer(r'\{\s*"' + re.escape(key) + r'"\s*:', raw_text))
    if not starts:
        return None
    candidate = raw_text[starts[-1].start() :].strip()
    if candidate.endswith("```"):
        candidate = candidate[:-3].rstrip()
    trailing = max(candidate.rfind(character) for character in '}]"')
    if trailing != -1:
        candidate = candidate[: trailing + 1]

    stack = []
    in_string = escaped = False
    pairs = {"}": "{", "]": "["}
    for character in candidate:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "{[":
            stack.append(character)
        elif character in "}]":
            if not stack or stack.pop() != pairs[character]:
                return None

    if in_string or not stack:
        return None
    closers = {"{": "}", "[": "]"}
    repaired = candidate + "".join(closers[opener] for opener in reversed(stack))
    try:
        json.loads(repaired)
    except json.JSONDecodeError:
        return None
    return repaired


def parse_verification_response(
    raw_text: str,
    criteria: Criteria,
) -> tuple[list[dict[str, Any]], bool]:
    """Return ``(violated_criteria, repaired)`` from one verifier response.

    Every criterion must be judged exactly once; only the failures come back,
    each as ``{"criterion_number", "criterion", "explanation"}``. ``repaired``
    reports whether the JSON had to be closed after a truncated response.
    """
    repaired = False
    try:
        data = parse_final_json_object(raw_text, "criteria")
    except ValueError as original_error:
        repaired_text = repair_missing_json_closers(raw_text)
        if repaired_text is None:
            raise original_error
        data = json.loads(repaired_text)
        repaired = True

    judgments = data.get("criteria")
    if not isinstance(judgments, list):
        raise ValueError("Expected 'criteria' to be a list.")

    violations = []
    seen = set()
    for index, judgment in enumerate(judgments):
        if not isinstance(judgment, dict):
            raise ValueError(f"criteria[{index}] must be an object.")
        number = judgment.get("criterion")
        satisfied = judgment.get("satisfied")
        explanation = judgment.get("explanation")
        if type(number) is not int or not 1 <= number <= len(criteria):
            raise ValueError(f"criteria[{index}].criterion must be an integer in 1-{len(criteria)}.")
        if number in seen:
            raise ValueError(f"Criterion {number} was judged more than once.")
        if type(satisfied) is not int or satisfied not in (0, 1):
            raise ValueError(f"criteria[{index}].satisfied must be 0 or 1.")
        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError(f"criteria[{index}].explanation must be a nonempty string.")
        seen.add(number)
        if not satisfied:
            violations.append(
                {
                    "criterion_number": number,
                    "criterion": criteria[number - 1][0],
                    "explanation": explanation.strip(),
                }
            )
    missing = sorted(set(range(1, len(criteria) + 1)) - seen)
    if missing:
        raise ValueError(f"Missing judgments for criteria: {missing}.")
    violations.sort(key=lambda violation: violation["criterion_number"])
    return violations, repaired


def unescape_newlines(text: str) -> str:
    """Turn literal backslash-n sequences (double-escaped by the generator) into newlines."""
    return text.replace("\\r\\n", "\n").replace("\\n", "\n")
