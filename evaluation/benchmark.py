"""Recompute the initial and trained scores from saved reader probabilities."""

import json
from pathlib import Path
from math import fsum
from statistics import mean
from evaluation.metrics import brier_skill

OUTPUTS = Path(__file__).resolve().parents[1] / "logs/main-results"


def score_mcq(p, correct, *, tie_tol=0):
    if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in p):
        raise ValueError("Expected probabilities between 0 and 1")
    total = fsum(p)
    if total > 1 + 1e-9:
        raise ValueError("Probabilities sum to more than 1")
    # The benchmark spreads any unassigned mass equally over all options.
    remainder = max(0, 1 - total) / len(p)
    skill = brier_skill({i: x + remainder for i, x in enumerate(p)}, correct)
    best = max(p)
    winners = [best - x <= tie_tol for x in p]
    top1 = 1 / sum(winners) if winners[correct] else 0
    return skill, top1


def score_question(distributions, correct, *, tie_tol=0):
    scores = [score_mcq(p, key, tie_tol=tie_tol)
              for p, key in zip(distributions, correct, strict=True)]
    skill, top1 = zip(*scores)
    return {"brier_skill": mean(skill), "top1": mean(top1)}


def benchmark(model_dir):
    results = {}
    for domain in ("news", "reddit", "science"):
        with (model_dir / f"{domain}.jsonl").open() as source:
            rows = list(map(json.loads, source))
        for model in ("initial", "trained"):
            # The hosted Inkling baselines counted numerical near-ties as ties.
            tol = 1e-10 if model == "initial" and model_dir.name.startswith("inkling") else 0
            scores = [score_question(row[model], row["correct"], tie_tol=tol)
                      for row in rows if model in row]
            results[domain, model] = (len(scores), mean(s["brier_skill"] for s in scores),
                                      mean(s["top1"] for s in scores))
    for model in ("initial", "trained"):
        n, skill, top1 = zip(*(v for (d, m), v in results.items() if m == model))
        results["overall", model] = sum(n), mean(skill), mean(top1)
    return results


if __name__ == "__main__":
    for folder in ("qwen4", "inkling2-mini", "inkling2-small"):
        print(f"\n{folder}\nDomain    Policy       N    Skill    Top-1")
        for (domain, policy), (n, skill, top1) in benchmark(OUTPUTS / folder).items():
            print(f"{domain:9} {policy:8} {n:5}   {skill:.4f}   {top1:.4f}")
