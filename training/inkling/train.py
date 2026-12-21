"""Single-turn Inkling environment for the Tinker Cookbook RL loop."""

import argparse
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import random

import chz
import httpx
import tinker
from tinker_cookbook.renderers import get_text_content
from tinker_cookbook.rl import train
from tinker_cookbook.rl.rollout_limits import RolloutLimits, TerminationRewardPolicy
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder, StepResult

from evaluation.cases import forecast_prompt
from evaluation.direct_mapping import DirectMapping
from inference.tinker import inkling_reasoning, inkling_renderer
from .openrouter_writer import OpenRouterJudge, openrouter_judge
from .metrics import ForecastLogger


@dataclass
class Forecast(Env):
    group: "ForecastGroup"
    prompt: tinker.ModelInput

    @property
    def rollout_limits(self):
        return RolloutLimits(max_turn_tokens=self.group.max_tokens)

    async def initial_observation(self):
        return self.prompt, inkling_renderer(self.group.model).get_stop_sequences()

    async def step(self, action, *, extra=None):
        group = self.group
        case = group.case
        message, end = inkling_renderer(group.model).parse_response(action)
        truncated = (extra or {}).get("stop_reason") == "length"
        forecast = get_text_content(message).strip() if end.is_clean else ""
        valid = bool(forecast and not truncated and not message.get("tool_calls")
                     and not message.get("unparsed_tool_calls"))
        metrics = {"format_valid": float(valid), "truncated": float(truncated), "reader_scored": 0.,
                   "visible_words": len(forecast.split())}
        logs = {"sample_id": case["sample_id"], "parent_id": case["group_id"], "forecast": forecast,
                "domain": case["domain"], "parse_termination": str(end)}
        if group.mode == "eval" and (reasoning := inkling_reasoning(message)):
            logs["forecast_reasoning"] = reasoning
        reward = 0.
        if valid:
            logs["reader_option_permutations"] = case["option_permutations"]

            async def grade(messages, turn, session_id):
                record = await group.writer.grade(messages, sample_id=case["sample_id"],
                                                  mode=group.mode, turn=turn, session_id=session_id)
                metrics["haiku_cost_usd"] = metrics.get("haiku_cost_usd", 0.) + record["cost_usd"]
                if turn == "probability":
                    metrics["reader_output_tokens"] = record["usage"]["output_tokens"]
                    metrics["reader_retried_length"] = float(record.get("retried_length", False))
                if record["finish_reason"] != "end_turn":
                    raise ValueError(f"{turn} judge did not finish: {record['finish_reason']}")
                return record["final_response"]

            evaluator = DirectMapping(
                lambda messages, session_id=None: grade(messages, "probability", session_id),
                writing_complete=lambda messages, session_id=None: grade(messages, "writing", session_id),
                spread_unassigned=group.spread_unassigned, writing_flag_weight=group.writing_weight,
                cache_reader_prefix=group.cache_reader_prefix)
            try:
                result = await evaluator(case, forecast, train=group.mode == "train")
                reward = result["reward"]
                metrics.update(result["metrics"], reader_scored=1.)
                logs["evaluation"] = result
            except (httpx.HTTPError, RuntimeError, ValueError) as error:
                if group.mode == "train":
                    raise
                logs["reader_error"] = str(error)
        return StepResult(reward, True, tinker.ModelInput.empty(), [], metrics=metrics, logs=logs)


@dataclass(frozen=True)
class ForecastGroup(EnvGroupBuilder):
    case: dict
    model: str
    effort: float
    count: int
    mode: str
    writer: OpenRouterJudge
    writing_weight: float
    invalid_penalty: float
    prompt_budget: int
    max_tokens: int = 8192
    spread_unassigned: bool = False
    cache_reader_prefix: bool = False

    async def make_envs(self):
        if "option_permutations" not in self.case:
            raise ValueError(f"Freeze the case before RL: {self.case['sample_id']}")
        messages = forecast_prompt(self.case)
        prompt = inkling_renderer(self.model).build_generation_prompt(messages, effort=self.effort)
        budget = self.prompt_budget - self.max_tokens
        if prompt.length > budget:
            raise ValueError(f"{self.case['sample_id']} exceeds the prompt budget: {prompt.length} > {budget}")
        return [Forecast(self, prompt) for _ in range(self.count)]

    async def compute_group_rewards(self, trajectory_group, env_group):
        # PRIME's invalid-policy penalty is relative to the worst valid *shaped* reward.
        turns = [trajectory.transitions[-1] for trajectory in trajectory_group]
        good = [turn.reward for turn in turns if turn.metrics["format_valid"]]
        penalty = min(good) - self.invalid_penalty if good and self.mode == "train" else 0.
        return [(0. if turn.metrics["format_valid"] else penalty, {}) for turn in turns]

    def termination_policy(self):
        # Our single-turn format penalty already handles length stops explicitly.
        return TerminationRewardPolicy()

    def logging_tags(self):
        return [self.case["domain"]]


@dataclass
class ForecastDataset(RLDataset):
    rows: list[dict]
    batch_size: int
    group_options: dict
    max_tokens: int
    max_tokens_by_domain: dict
    batches: int | None = None

    def __len__(self):
        return self.batches or len(self.rows)

    def get_batch(self, index):
        start = index * self.batch_size
        # The async trainer draws replacement groups when all forecasts get the same reward.
        stop = len(self.rows) if index + 1 == len(self) else start + self.batch_size
        return [ForecastGroup(case, **self.group_options,
                              max_tokens=self.max_tokens_by_domain.get(case["domain"], self.max_tokens))
                for case in self.rows[start:stop]]


@chz.chz
class ForecastData(RLDatasetBuilder):
    data: str
    settings: dict
    writing_receipts: str = ""

    async def __call__(self):
        root = Path(self.data)
        settings = self.settings
        options = dict(model=settings["model"], effort=settings["effort"],
                       writer=openrouter_judge(Path(self.writing_receipts), **settings["openrouter_grader"]),
                       writing_weight=settings["writing_flag_weight"], invalid_penalty=settings["invalid_penalty"],
                       prompt_budget=settings["context_tokens"], spread_unassigned=settings["spread_unassigned"],
                       cache_reader_prefix=settings.get("cache_reader_prefix", False))
        caps = (settings["max_tokens"], settings.get("max_tokens_by_domain", {}))
        train_rows = [json.loads(line) for path in sorted(root.glob("train.*.jsonl")) for line in path.open()]
        random.Random(settings["seed"]).shuffle(train_rows)
        eval_rows = [json.loads(line) for path in sorted(root.glob("eval.*.jsonl")) for line in path.open()]
        return (ForecastDataset(train_rows, settings["groups_per_batch"],
                                dict(**options, count=settings["group_size"], mode="train"), *caps, batches=settings["max_steps"]),
                ForecastDataset(eval_rows, 1, dict(**options, count=1, mode="eval"), *caps))


class WarmupOptimizer:
    """Schedule the optimizer step without changing the Cookbook rollout loop."""

    def __init__(self, client, settings):
        self.client = client
        self.settings = settings
        self.step = 0

    def __getattr__(self, name):
        return getattr(self.client, name)

    def optim_step(self, params):
        lr = self.settings["learning_rate"]
        warmup = self.settings["warmup_steps"]
        if self.step < warmup:
            start = self.settings["warmup_start_factor"]
            lr *= start + (1 - start) * self.step / warmup
        self.step += 1
        return self.client.optim_step(params.model_copy(update={
            "learning_rate": lr, "grad_clip_norm": self.settings["grad_clip_norm"],
        }))


def training_config(args):
    settings = json.loads(args.config.read_text())
    if settings["evaluator"] != "direct_mapping" or settings["prediction_format"] != "calibrated":
        raise ValueError("Inkling uses calibrated forecasts and direct mapping.")
    model = settings["model"]
    return train.Config(model_name=model, recipe_name="forecast", learning_rate=settings["learning_rate"],
        dataset_builder=ForecastData(data=str(args.data), settings=settings,
                                    writing_receipts=str(args.run / "results/writing_receipts.jsonl")),
        log_path=str(args.run / "tinker"), session_name=args.run.name, max_steps=settings["max_steps"],
        wandb_project=settings["wandb_project"], wandb_name=args.run.name,
        max_tokens=max([settings["max_tokens"], *settings.get("max_tokens_by_domain", {}).values()]),
        temperature=settings["temperature"], lora_rank=settings["lora_rank"],
        renderer_name=inkling_renderer(model).renderer_name, eval_every=settings["eval_every"], save_every=settings["save_every"],
        ttl_seconds=settings.get("ttl_seconds", 604800),
        compute_post_kl=settings.get("compute_post_kl", False),
        async_config=train.AsyncConfig(groups_per_batch=settings["groups_per_batch"],
            sampling_steps_ahead=settings["sampling_steps_ahead"], loss_fn="stable_reinforce", inflight_weight_updates=True),
        rolling_save_every=settings["rolling_save_every"], rolling_ttl_seconds=settings.get("rolling_ttl_seconds", 7200),
        remove_constant_reward_groups=True)


async def main(args):
    config = training_config(args)
    data = config.dataset_builder
    settings = data.settings
    (args.run / "results").mkdir(parents=True, exist_ok=False)
    logger = train.ml_log.setup_logging(log_dir=config.log_path, wandb_project=config.wandb_project,
                                        config=config, wandb_name=config.wandb_name)
    logger = ForecastLogger(logger.loggers)
    try:
        with openrouter_judge(Path(data.writing_receipts), **settings["openrouter_grader"]), \
                tinker.ServiceClient(display_name=config.session_name) as service:
            metadata = {}
            train.checkpoint_utils.add_renderer_name_to_user_metadata(metadata, config.renderer_name)
            client = await service.create_lora_training_client(config.model_name, rank=config.lora_rank,
                                                               user_metadata=metadata)
            dataset, validation = await data()
            strategy = train.default_rollout_strategy_for_model(config.model_name)
            dataset = train.with_default_rollout_settings(dataset, strategy=strategy)
            validation = train.with_default_rollout_settings(validation, strategy=strategy)
            catch = config.effective_catch_group_errors()
            evaluator = train.RLTestSetEvaluator(validation, max_tokens=config.max_tokens, catch_group_errors=catch)
            checkpoints = train.checkpoint_utils.CheckpointManager(
                training_client=client, service_client=service, log_path=config.log_path,
                save_every=config.save_every, ttl_seconds=config.ttl_seconds,
                rolling_save_every=config.rolling_save_every, rolling_ttl_seconds=config.rolling_ttl_seconds,
                store=logger.store)
            optimizer = WarmupOptimizer(client, settings)
            await train.do_async_training(
                start_batch=0, end_batch=config.max_steps, num_batches=config.max_steps, config=config,
                training_client=optimizer, kl_reference_client=None, evaluators=[evaluator], dataset=dataset,
                ml_logger=logger, tokenizer=train.get_tokenizer(config.model_name),
                error_counter=train.RolloutErrorCounter(), catch_group_errors=catch, checkpoint_mgr=checkpoints)
            await checkpoints.save_final_async(loop_state={"batch": optimizer.step})
    finally:
        logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
