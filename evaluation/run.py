"""Prepare one case file, run a standalone cell, or serve the same evaluator to RL."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager
import json
from pathlib import Path

import httpx

from inference.eval_usage import record_usage, usage_case, usage_path, usage_request

from . import NAMES, make_evaluator
from .base_model_perplexity import fit_reward_clip
from .cases import forecast_prompt, freeze_case, case_from_parquet
from .direct_mapping import WRITING_FLAG_WEIGHT
from .direct_mcq import messages as mcq_messages
from .structured_prediction import validate


def hosted_complete(settings, resources, *, role="reader"):
    from inference.anthropic_chat import client_for, is_anthropic_model

    settings = {"temperature": None, **settings}
    backend = settings.pop("backend", None)
    retry_max_tokens = settings.pop("retry_max_tokens", None)
    max_connections = settings.pop("max_connections", 64)
    checkpoint = {}
    if settings["model"].startswith("thinkingmachines/Inkling"):
        from inference.tinker import TinkerClient

        backend = "tinker"
        model_path = settings.pop("model_path", None)
        if model_path is not None:
            checkpoint["model_path"] = model_path
        client = resources.enter_context(TinkerClient(model=settings["model"], concurrency=64,
                                                      model_path=model_path))
        ask = client.chat_async
    else:
        if backend == "openai" or settings["model"].removeprefix("openai/").startswith("gpt-"):
            from inference.openai_eval import OpenAIEvalClient

            backend = "openai"
            client = OpenAIEvalClient()
            resources.callback(client.client.close)
        elif backend == "openrouter":
            from inference.openrouter import OpenRouterClient, providers_for

            providers = settings.pop("providers", providers_for(settings["model"]))
            client = OpenRouterClient(providers=tuple(providers) if providers is not None else None,
                                      max_connections=max_connections)
            resources.callback(client.client.close)
        elif backend == "prime_qwen4":
            from inference.qwen4_native import Qwen4NativeClient

            model = settings["model"]
            client = Qwen4NativeClient(settings.pop("base_url"), tokenizer=settings.pop("tokenizer", model),
                                       max_model_len=settings.pop("max_model_len", 24576),
                                       reasoning_effort=settings.get("reasoning_effort", "high"))
            resources.callback(client.client.close)
        elif url := settings.pop("base_url", None):
            from inference.openai_compatible import OpenAICompatibleClient

            backend = backend or "openai_compatible"
            client = OpenAICompatibleClient(base_url=url, api_key_var=settings.pop("api_key_var", "MODEL_API_KEY"))
        else:
            client = client_for(settings["model"])
            backend = "anthropic" if is_anthropic_model(settings["model"]) else "openrouter"

        async def ask(**kwargs):
            return await asyncio.to_thread(client.chat, **kwargs)

    async def complete(messages, *, session_id=None, with_usage=False, with_reasoning=False):
        options = dict(settings)
        if session_id is not None:
            options["session_id"] = session_id

        async def request(options):
            details = {"backend": backend, "role": role, "options": {**options, **checkpoint}}
            with usage_request(**details):
                response = await ask(messages=messages, **options)
            record_usage(response, **details)
            return response

        response = await request(options)
        raw = response.response_json
        finish = raw["choices"][0]["finish_reason"] if "choices" in raw else raw.get("stop_reason")
        if finish in ("length", "max_tokens") and retry_max_tokens is not None:
            response = await request({**options, "max_tokens": retry_max_tokens})
            raw = response.response_json
            finish = raw["choices"][0]["finish_reason"] if "choices" in raw else raw.get("stop_reason")
        if finish not in ("stop", "end_turn") or not response.raw_text.strip():
            raise ValueError(f"Incomplete model reply: {finish}")
        if with_reasoning:
            return response.raw_text, response.raw_reasoning
        return (response.raw_text, response.usage or {}) if with_usage else response.raw_text

    return complete


def build(settings, resources):
    name = settings["evaluator"]
    if name == "base_model_perplexity":
        from evaluation.likelihood.readernll import ReaderNLLClient, ReaderNLLConfig

        reader = ReaderNLLClient(ReaderNLLConfig(**settings["base_model"]))
        return make_evaluator(name, target_logprob=reader.target_logprob, reward_clip=settings.get("reward_clip"))
    if settings.get("rescale_reader_probabilities"):
        from .direct_mapping import messages
        from .metrics import mean_top_1_accuracy
        from .probabilities import parse_probabilities, rescaled, score_probabilities, spread_brier_skill

        complete = hosted_complete(settings["reader"], resources)

        async def evaluate(case, forecast, *, train=False):
            response = await complete(messages(case, forecast))
            adjusted, count = rescaled(response)
            dimensions = case["dimensions"]
            probabilities = parse_probabilities(adjusted, dimensions, include_catch_all=True)
            scores = score_probabilities(dimensions, probabilities, include_catch_all=True)
            brier = (spread_brier_skill(scores) if settings.get("spread_unassigned", True)
                     else scores["mean_brier_skill"])
            return {"score": brier, "metrics": {"brier_skill": brier,
                    "top_1_accuracy": mean_top_1_accuracy(scores["dimensions"])},
                    "scores": scores, "response": response, "rescaled_claims": count}

        return evaluate
    complete = hosted_complete(settings["reader"], resources) if "reader" in settings else None
    writer = hosted_complete(settings["writer"], resources, role="writer") if "writer" in settings else None
    frozen_priors = None
    if paths := settings.get("prior_files"):
        frozen_priors = {}
        for path in map(Path, paths):
            for record in rows(path):
                key = record["domain"], record["sample_id"], record["prompt_sha256"]
                if record["reader"] != settings["reader"] or key in frozen_priors:
                    raise ValueError(f"Different or duplicate reader prior in {path}: {key}")
                frozen_priors[key] = record["response"]
    prefix_cache = settings.get("prefix_cache", False)
    if prefix_cache and (name != "multiturn_reader_ig" or settings["reader"].get("backend") != "openrouter"):
        raise ValueError("Prefix caching is only configured for OpenRouter multi-turn readers")
    return make_evaluator(name, complete=complete, writing_complete=writer,
                          spread_unassigned=settings.get("spread_unassigned", False), frozen_priors=frozen_priors,
                          prefix_cache=prefix_cache,
                          writing_flag_weight=settings.get("writing_flag_weight", WRITING_FLAG_WEIGHT))


def rows(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


async def _with_retries(attempts, fn):
    for attempt in range(attempts):
        try:
            return await fn()
        except (httpx.HTTPError, RuntimeError, ValueError):
            if attempt + 1 >= attempts:
                raise


async def run(settings, cases, output, forecasts, resources, *, usage=None):
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=64))
    evaluate = build(settings, resources)
    name = settings["evaluator"]
    attempts = max(1, settings.get("attempts", 3))
    structured = settings.get("prediction_format") == "structured"
    predict = None
    if forecasts is None:
        predictor = dict(settings["predictor"])
        caps = predictor.pop("max_tokens_by_domain", {})
        if cases and cases[0]["domain"] in caps:
            predictor["max_tokens"] = caps[cases[0]["domain"]]
        predict = hosted_complete(predictor, resources, role="forecast")
    pool = asyncio.Semaphore(64)

    async def one(case):
        result = {"sample_id": case["sample_id"], "domain": case["domain"]}
        async with pool, usage_case(usage, case, evaluator=name):
            try:
                if forecasts is None:
                    prompt = mcq_messages(case) if name == "direct_mcq" else forecast_prompt(case, structured=structured)

                    async def generate_and_maybe_score():
                        forecast, reasoning = await predict(prompt, with_reasoning=True)
                        if not forecast.strip():
                            raise ValueError("Missing visible forecast")
                        if structured and name != "direct_mcq":
                            validate(forecast)
                        scored = await evaluate(case, forecast) if name == "direct_mcq" else None
                        return forecast, reasoning, scored

                    forecast, reasoning, scored = await _with_retries(settings.get("forecast_attempts", attempts), generate_and_maybe_score)
                else:
                    saved = forecasts[case["sample_id"]]
                    forecast = saved["forecast"]
                    reasoning = saved.get("forecast_reasoning")
                    if not forecast.strip():
                        raise ValueError("Missing visible forecast")
                    if structured and name != "direct_mcq":
                        validate(forecast)
                    scored = None
                result["forecast"] = forecast
                if reasoning:
                    result["forecast_reasoning"] = reasoning
                result.update(scored if scored is not None else await _with_retries(
                    settings.get("reader_attempts", attempts), lambda: evaluate(case, forecast)))
            except Exception as error:
                result["error"] = f"{type(error).__name__}: {error}"
            return result

    # One scheduler cell per invocation. Each worker goes straight from prediction to reading.
    for done in asyncio.as_completed(one(case) for case in cases):
        output.write(json.dumps(await done) + "\n")
        output.flush()


def serve(config, port, resources, *, workers=64, usage=None):
    from fastapi import FastAPI, HTTPException
    import uvicorn

    executor = resources.enter_context(ThreadPoolExecutor(max_workers=workers))
    evaluators = {settings["evaluator"]: build(settings, resources) for settings in config}
    if len(evaluators) != len(config):
        raise ValueError("Configure only one backend per evaluator in an RL reader service")

    @asynccontextmanager
    async def lifespan(_):
        asyncio.get_running_loop().set_default_executor(executor)
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"evaluators": list(evaluators)}

    @app.post("/evaluate/{name}")
    async def evaluate(name: str, request: dict):
        if name not in evaluators:
            raise HTTPException(404, f"Evaluator not configured: {name}")
        try:
            async with usage_case(usage, request["case"], evaluator=name):
                return await evaluators[name](request["case"], request["forecast"], train=request["train"])
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    uvicorn.run(app, host="127.0.0.1", port=port)


async def training_score(client: httpx.AsyncClient, name, case, forecast, *, train):
    response = await client.post(f"/evaluate/{name}", json={"case": case, "forecast": forecast, "train": train})
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("prepare")
    prepare.add_argument("domain", choices=("news", "reddit", "science"))
    prepare.add_argument("raw", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--seed", type=int, help="Shuffle raw JSONL options (default 0)")
    prepare.add_argument("--limit", type=int)
    eval_cell = modes.add_parser("eval", help=f"Run one domain/model/condition cell. Evaluators: {', '.join(NAMES)}")
    eval_cell.add_argument("config", type=Path)
    eval_cell.add_argument("cases", type=Path)
    eval_cell.add_argument("output", type=Path)
    eval_cell.add_argument("--forecasts", type=Path)
    eval_cell.add_argument("--resume", action="store_true")
    calibration = modes.add_parser("fit-likelihood-clip", help="Fit p99 from raw initial-policy likelihood score journals")
    calibration.add_argument("scores", nargs="+", type=Path)
    calibration.add_argument("--output", type=Path, required=True)
    server = modes.add_parser("serve")
    server.add_argument("config", type=Path)
    server.add_argument("--port", type=int, required=True)
    server.add_argument("--workers", type=int, default=64)
    server.add_argument("--usage-log", type=Path, help="Defaults to a usage journal next to the config")
    args = parser.parse_args()
    if args.mode == "serve":
        with ExitStack() as resources, (args.usage_log or usage_path(args.config)).open("a", buffering=1) as journal:
            serve(json.loads(args.config.read_text()), args.port, resources, workers=args.workers, usage=journal)
    elif args.mode == "fit-likelihood-clip":
        gains = [row["metrics"]["gain_per_token"] for path in args.scores for row in rows(path) if "error" not in row]
        result = {"reward_clip": fit_reward_clip(gains), "quantile": 0.99,
                  "valid_rollouts": len(gains), "scores": [str(path.resolve()) for path in args.scores]}
        with args.output.open("x") as output:
            json.dump(result, output, indent=2)
            output.write("\n")
    elif args.mode == "prepare":
        if args.raw.suffix == ".parquet":
            import pyarrow.parquet as pq

            if args.seed is not None:
                parser.error("Parquet options are already frozen.")
            cases = [case_from_parquet(row, args.domain) for row in pq.read_table(args.raw).to_pylist()[:args.limit]]
        else:
            cases = []
            for row in rows(args.raw)[:args.limit]:
                date = row.get("decision_date") or row.get("date")
                if not date:
                    raise ValueError(f"Missing decision date: {row['sample_id']}")
                case = {**row, "domain": args.domain, "decision_date": date,
                        "group_id": row.get("group_id") or row.get("source_id") or row["sample_id"]}
                cases.append(freeze_case(case, seed=args.seed or 0))
        with args.output.open("x") as output:
            output.writelines(json.dumps(case) + "\n" for case in cases)
    else:
        cases = rows(args.cases)
        if len({case["domain"] for case in cases}) != 1 or len({case["sample_id"] for case in cases}) != len(cases):
            raise ValueError("Each job needs one domain and unique case IDs")
        if any("option_permutations" not in case for case in cases):
            raise ValueError("Prepare and freeze the case file before use")
        forecasts = None if args.forecasts is None else {row["sample_id"]: row for row in rows(args.forecasts)}
        if args.resume and args.output.exists():
            kept = {row["sample_id"]: row for row in rows(args.output) if "error" not in row}
            args.output.write_text("".join(json.dumps(row) + "\n" for row in kept.values()))
            cases = [case for case in cases if case["sample_id"] not in kept]
            if not cases:
                return
            stream = args.output.open("a")
        else:
            stream = args.output.open("x")
        with stream as output, ExitStack() as resources, usage_path(args.output).open("a", buffering=1) as journal:
            asyncio.run(run(json.loads(args.config.read_text()), cases, output, forecasts, resources, usage=journal))


if __name__ == "__main__":
    main()
