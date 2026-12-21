"""Freeze question text, prompts and MCQ letter assignments before sampling."""

from random import Random

from evaluation.forecast import forecast_messages
from curation import CATCH_ALL


def freeze_case(row, *, seed=0):
    if "option_permutations" in row:
        raise ValueError(f"Already frozen: {row['sample_id']}")
    dimensions, permutations = [], []
    for index, dimension in enumerate(row["dimensions"]):
        levels, truth = dimension["levels"], dimension["truth"]
        if truth not in levels or len(set(levels)) != len(levels):
            raise ValueError(f"Invalid option key: {row['sample_id']} claim {index + 1}")
        order = [i for i, level in enumerate(levels) if level != CATCH_ALL]
        Random(f"{seed}:{row['sample_id']}:{index}").shuffle(order)
        order.extend(i for i, level in enumerate(levels) if level == CATCH_ALL)
        dimensions.append({**dimension, "levels": [levels[i] for i in order]})
        permutations.append(order)
    if not dimensions:
        raise ValueError(f"No scorable MCQs: {row['sample_id']}")
    return {**row, "dimensions": dimensions, "option_permutations": permutations}


def forecast_prompt(case, *, structured=False):
    return forecast_messages(domain=case["domain"], decision_date=case["decision_date"],
        background=case["background"], question=case["question"], structured=structured)


def case_from_parquet(row, domain):
    dimensions = []
    for mcq in row["mcqs"]:
        levels, truth = mcq["options"], mcq["correct_option_text"]
        if truth not in levels or len(set(levels)) != len(levels) or CATCH_ALL in levels[:-1]:
            raise ValueError(f"Invalid options: {row['sample_id']} / {mcq['mcq_id']}")
        dimensions.append(dict(claim=mcq["question"], levels=levels, truth=truth, mcq_id=mcq["mcq_id"]))
    if not dimensions:
        raise ValueError(f"No MCQs: {row['sample_id']}")
    return dict(sample_id=row["sample_id"], group_id=row["source_id"], domain=domain,
                decision_date=str(row["forecast_date"]), background=row["background"], question=row["question"],
                answer=row["reference_answer"], dimensions=dimensions,
                option_permutations=[list(range(len(d["levels"]))) for d in dimensions])
