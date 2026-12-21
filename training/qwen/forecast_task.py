"""Build PRIME forecasting tasks and score one reply per question."""

import json
from functools import cache
from pathlib import Path
from typing import Literal

import httpx
import verifiers.v1 as vf

from evaluation.cases import forecast_prompt
from evaluation.direct_mcq import evaluate as score_mcq, messages as mcq_messages
from evaluation.run import training_score
from evaluation.structured_prediction import validate


class Config(vf.TaskConfig):
    evaluator: Literal["direct_mapping", "direct_mcq", "multiturn_reader_ig", "base_model_perplexity"] = "direct_mapping"
    evaluator_url: str = "http://127.0.0.1:8101"
    mode: Literal["train", "eval"] = "train"
    prediction_format: Literal["calibrated", "structured"] = "calibrated"
    close_think_token_id: int | None = 248069


class Data(vf.TaskData):
    case: dict


@cache
def reader(url):
    return httpx.AsyncClient(base_url=url, timeout=1800., trust_env=False)


class Forecast(vf.Task[Data, vf.State, Config]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=1.)
    async def forecast_reward(self, trace: vf.Trace) -> float:
        case, config = self.data.case, self.config
        forecast = trace.last_reply.strip()
        trace.info["reader_option_permutations"] = case["option_permutations"]
        if trace.is_truncated or not forecast:
            trace.record_metric("format_valid", 0.)
            return 0.  # ForecastGRPO applies the group penalty.
        if config.close_think_token_id is not None:
            sampled = next((node for node in reversed(trace.nodes) if node.sampled), None)
            closed = sampled is not None and (
                any(mask and token == config.close_think_token_id
                    for token, mask in zip(sampled.token_ids, sampled.mask, strict=True))
                if len(sampled.token_ids)
                else getattr(getattr(sampled, "message", None), "reasoning_content", None) is not None
            )
            if not closed:
                trace.record_metric("format_valid", 0.)
                return 0.
        try:
            if config.evaluator == "direct_mcq":
                result = await score_mcq(case, forecast)
            else:
                if config.prediction_format == "structured":
                    validate(forecast)
                result = None
        except ValueError as error:
            trace.info["prediction_parse_error"] = str(error)
            trace.record_metric("format_valid", 0.)
            return 0.
        if result is None:
            try:
                result = await training_score(reader(config.evaluator_url), config.evaluator, case, forecast,
                                              train=config.mode == "train")
            except (httpx.HTTPError, ValueError) as error:
                if config.mode == "train":
                    raise
                trace.info["reader_error"] = str(error)
                trace.record_metrics({"format_valid": 1., "reader_scored": 0., "visible_words": len(forecast.split())})
                return 0.
        trace.record_metrics({"format_valid": 1., "reader_scored": 1., "visible_words": len(forecast.split()),
                              **result["metrics"]})
        if config.evaluator in ("direct_mapping", "direct_mcq"):
            trace.record_metric("direct_brier_skill", result["score"])
        trace.info["evaluator"] = config.evaluator
        trace.info["evaluation"] = result
        return result["reward"]


class TasksetConfig(vf.TasksetConfig):
    data: Path
    task: Config


class ForecastTaskset(vf.Taskset[Forecast, TasksetConfig]):
    def load(self):
        config = self.config.task
        tasks = []
        with self.config.data.open() as source:
            for idx, case in enumerate(map(json.loads, source)):
                if "option_permutations" not in case:
                    raise ValueError(f"Freeze the case before RL: {case['sample_id']}")
                prompt = (mcq_messages(case) if config.evaluator == "direct_mcq" else
                          forecast_prompt(case, structured=config.prediction_format == "structured"))
                tasks.append(Forecast(Data(idx=idx, prompt=prompt, case=case), config))
        return tasks


__all__ = ["ForecastTaskset"]
