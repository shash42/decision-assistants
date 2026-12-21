"""Load the training questions and select validation questions by sample ID."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from evaluation.cases import case_from_parquet, freeze_case

DOMAINS = ("news", "reddit", "science")
DATASET = "shash42/decision-assistants"
REVISION = "26363d999b5d038d8c878b83ee6ac8200e165a74"


def load_domain(domain):
    train, validation = [
        pq.read_table(hf_hub_download(DATASET, f"{domain}/{split}.parquet",
                                      repo_type="dataset", revision=REVISION)).to_pylist()
        for split in ("train", "q3_val")
    ]
    ids = {row["sample_id"] for row in train + validation}
    if len(ids) != len(train) + len(validation):
        raise ValueError(f"Duplicate or overlapping sample IDs in {domain}")
    validation.sort(key=lambda row: sha256(f"42:{domain}:{row['sample_id']}".encode()).digest())
    return train, validation[:200]


def prepare(output, model):
    output.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS:
        train, validation = load_domain(domain)
        for split, rows in (("train", train), ("eval", validation)):
            with (output / f"{split}.{domain}.jsonl").open("x") as stream:
                for row in rows:
                    case = case_from_parquet(row, domain)
                    # Qwen used a second fixed option shuffle on Science training questions.
                    if model == "qwen" and domain == "science" and split == "train":
                        del case["option_permutations"]
                        case = freeze_case(case, seed=0)
                    stream.write(json.dumps(case, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("qwen", "inkling"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.output, args.model)
