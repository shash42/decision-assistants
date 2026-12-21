"""Use the same privileged chat turn for offline rewrites and OPSD."""

from hashlib import sha256
from pathlib import Path

REWRITE_INPUT = "calibrated_forecast"
TEMPLATE = Path(__file__).with_name("rewrite.txt")
TEACHER_CONTEXT = 49152


def rewrite_messages(template, case, draft):
    public, = case["messages"]
    if public["role"] != "user":
        raise ValueError("Expected the public calibrated forecast user turn")
    content = template.format(
        effect_question=public["content"],
        decision_date=case["decision_date"], original=draft, reference=case["reference"],
    )
    return [{"role": "user", "content": content}]


def sample_cases(cases, count):
    """Order examples by a seeded hash of the question ID."""
    return sorted(cases, key=lambda row: sha256(f'42:{row["sample_id"]}'.encode()).digest())[:count]
