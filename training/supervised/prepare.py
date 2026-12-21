"""Build matched train and validation sets for supervised fine-tuning."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

from evaluation.forecast import forecast_messages
from training.data import DOMAINS, load_domain
from .teacher_prompt import REWRITE_INPUT, TEMPLATE

LABEL_FILES = ("draft", "haiku_distill", "self_distill")


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def write_rows(path, rows):
    with path.open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def answer(text):
    if not text.strip() or "<think>" in text or "</think>" in text:
        raise ValueError("Expected a complete visible forecast or reference answer")
    return text.strip()


def load_labels(path, expected_ids, *, complete=True):
    labels = {}
    for row in read_rows(path):
        sample_id = row["sample_id"]
        if sample_id in labels or sample_id not in expected_ids:
            raise ValueError(f"Duplicate or unexpected ID in {path}: {sample_id}")
        labels[sample_id] = answer(row["text"])
    if complete and labels.keys() != expected_ids:
        raise ValueError(f"{path} missing {len(expected_ids - labels.keys())} targets")
    return labels


def prepare(root):
    for domain in DOMAINS:
        train, validation = load_domain(domain)
        for split, rows in (("train", train), ("heldout", validation)):
            folder = root / split / domain
            folder.mkdir(parents=True, exist_ok=True)
            cases = []
            for row in rows:
                decision_date = str(row["forecast_date"])
                messages = forecast_messages(domain=domain, decision_date=decision_date,
                                             background=row["background"], question=row["question"])
                case = {"sample_id": row["sample_id"], "decision_date": decision_date,
                        "messages": messages, "reference": answer(row["reference_answer"])}
                if split == "train":
                    case.update(background=row["background"], question=row["question"])
                cases.append(case)
            write_rows(folder / "cases.jsonl", cases)


def export(root, target):
    output = root / target
    output.mkdir(exist_ok=True)
    for split, name in (("train", "train"), ("heldout", "validation")):
        examples = []
        for domain in DOMAINS:
            folder = root / split / domain
            cases = read_rows(folder / "cases.jsonl")
            if target != "reference":
                metadata = json.loads((folder / f"{target}.inputs.json").read_text())
                expected = {"cases": digest(folder / "cases.jsonl")}
                if target == "self_distill":
                    expected.update(draft=digest(folder / "draft.jsonl"), rewrite=digest(TEMPLATE))
                    if metadata["rewrite_input"] != REWRITE_INPUT:
                        raise ValueError(f"Different rewrite prompt in {folder}")
                if metadata["sources_sha256"] != expected:
                    raise ValueError(f"Labels do not match {folder}")
                labels = load_labels(folder / f"{target}.jsonl", {row["sample_id"] for row in cases})
            for case in cases:
                sample_id = case["sample_id"]
                text = case["reference"] if target == "reference" else labels[sample_id]
                messages = [*case["messages"], {"role": "assistant", "content": text}]
                examples.append({"sample_id": sample_id, "domain": domain, "messages": messages})
        write_rows(output / f"{name}.jsonl", examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--target", choices=("reference", "haiku_distill", "self_distill"), default="reference")
    args = parser.parse_args()
    if args.target == "reference":
        prepare(args.root)
    export(args.root, args.target)
