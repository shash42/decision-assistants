"""Pair each public student prompt with its privileged teacher prompt."""

import argparse
from pathlib import Path

from .prepare import DOMAINS, load_labels, read_rows, write_rows
from .teacher_prompt import TEMPLATE, sample_cases, rewrite_messages


def prepare(data, output):
    template = TEMPLATE.read_text()
    output.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS:
        folder = data / domain
        rows = read_rows(folder / "cases.jsonl")
        drafts = load_labels(folder / "draft.jsonl", {row["sample_id"] for row in rows})
        prepared = []
        for row in sample_cases(rows, len(rows)):
            sample_id = row["sample_id"]
            teacher, = rewrite_messages(template, row, drafts[sample_id])
            student, = row["messages"]
            prepared.append(dict(sample_id=sample_id, student=student["content"], teacher=teacher["content"]))
        write_rows(output / f"opsd.train.{domain}.jsonl", prepared)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.output)
