"""Shared formatting for prompt rubrics and response schemas."""

import json

Criteria = tuple[tuple[str, str], ...]


def format_criteria(criteria: Criteria) -> str:
    return "\n".join(
        f"{number}. **{name}**: {description}"
        for number, (name, description) in enumerate(criteria, start=1)
    )


def verification_schema(criteria: Criteria) -> str:
    return json.dumps(
        {
            "criteria": [
                {"criterion": number, "satisfied": 1, "explanation": "..."}
                for number in range(1, len(criteria) + 1)
            ]
        },
        ensure_ascii=False,
    )
