"""The calibrated test-set prompt plus a strict competing-outcome JSON format."""

import json
from math import fsum, isfinite
import re

from .cases import forecast_prompt


def messages(case):
    return forecast_prompt(case, structured=True)


def validate(response):
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Structured prediction contains duplicate keys")
        return obj

    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", response.strip(), re.DOTALL | re.IGNORECASE)
    obj = json.loads(fenced[1] if fenced else response, object_pairs_hook=unique_keys)
    if not isinstance(obj, dict) or set(obj) != {"predictions"}:
        raise ValueError("Expected a predictions object")
    outcomes = obj["predictions"]
    if not isinstance(outcomes, list) or not outcomes:
        raise ValueError("Predictions must be a nonempty list")
    for row in outcomes:
        if not isinstance(row, dict) or set(row) != {"prediction", "confidence", "reason"}:
            raise ValueError("Each outcome requires prediction, confidence and reason")
        if any(not isinstance(row[key], str) or not row[key].strip() for key in ("prediction", "reason")):
            raise ValueError("Prediction and reason must be nonempty strings")
        p = row["confidence"]
        if type(p) not in (int, float) or not isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Confidence must be a finite number in [0,1]")
    if fsum(row["confidence"] for row in outcomes) > 1 + 1e-9:
        raise ValueError("Outcome probabilities must sum to at most 1")
