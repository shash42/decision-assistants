"""Read the full visible forecast, optionally followed by seven writing checks."""

from functools import cache
from pathlib import Path
from uuid import uuid4

from evaluation.probabilities import (
    build_forecast_reader_messages,
    parse_probabilities,
    score_probabilities,
    spread_brier_skill,
)
from evaluation.metrics import mean_top_1_accuracy
from evaluation.writing_flags import parse_writing_flags

RUBRIC = Path(__file__).with_name("writing_followup.txt")
WRITING_FLAG_WEIGHT = 0.01


@cache
def writing_rubric():
    rubric = RUBRIC.read_text()
    fields = {line.split(" — ", 1)[0][2:] for line in rubric.splitlines() if line.startswith("- ")}
    return rubric, fields


def messages(case, forecast):
    domain, background, question = case["domain"], case["background"], case["question"]
    if domain != "science" and background:
        question = f"{background.strip()}\n\n{question.strip()}"
    return build_forecast_reader_messages(domain, question, forecast, case["dimensions"], background=background,
                                          include_catch_all=True)


class DirectMapping:
    def __init__(self, complete, *, writing_complete=None, spread_unassigned=False,
                 writing_flag_weight=WRITING_FLAG_WEIGHT, cache_reader_prefix=False):
        self.complete = complete
        self.writing_complete = writing_complete
        self.spread_unassigned = spread_unassigned
        self.writing_flag_weight = writing_flag_weight
        self.cache_reader_prefix = cache_reader_prefix

    async def __call__(self, case, forecast, *, train=False, writing_complete=None):
        prompt = messages(case, forecast)
        writer = writing_complete or self.writing_complete
        request = {}
        if self.cache_reader_prefix and writer is not None and writing_complete is None:
            # Keep the same breakpoint in both turns, before the reply and rubric.
            last = prompt[-1]
            prompt[-1] = {**last, "content": [{"type": "text", "text": last["content"],
                                               "cache_control": {"type": "ephemeral"}}]}
            request["session_id"] = uuid4().hex
        response = await self.complete(prompt, **request)
        dimensions = case["dimensions"]
        probabilities = parse_probabilities(response, dimensions, include_catch_all=True)
        scores = score_probabilities(dimensions, probabilities, include_catch_all=True)
        brier = spread_brier_skill(scores) if self.spread_unassigned else scores["mean_brier_skill"]
        result = {"score": brier, "reward": brier, "metrics": {
                      "brier_skill": brier, "top_1_accuracy": mean_top_1_accuracy(scores["dimensions"])},
                  "scores": scores, "response": response}
        if writer:
            import httpx

            rubric, fields = writing_rubric()
            try:
                reply = await writer([*prompt, {"role": "assistant", "content": response},
                                      {"role": "user", "content": rubric}], **request)
                flags = parse_writing_flags(reply, fields)
            except (httpx.HTTPError, RuntimeError, ValueError) as error:
                if train:
                    raise
                result["writing_error"] = str(error)
            else:
                adjustment = -self.writing_flag_weight * sum(flags.values())
                result["writing_flags"] = flags
                result["metrics"].update(writing_adjustment=adjustment, bad_writing_pct=100. * any(flags.values()))
                result["metrics"].update({f"writing/{key}": value for key, value in flags.items()})
                if train:
                    result["reward"] += adjustment
        return result
