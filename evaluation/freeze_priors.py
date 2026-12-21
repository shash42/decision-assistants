"""Generate or resume one domain's frozen belief priors for training or eval."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import httpx

from inference.eval_usage import usage_case, usage_path

from evaluation.probabilities import parse_probabilities
from evaluation.direct_mcq import messages
from evaluation.run import _with_retries, hosted_complete, rows


async def freeze(reader, cases, output, resources):
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=64))
    complete = hosted_complete(reader, resources)
    limit = asyncio.Semaphore(64)
    expected = {}
    for case in cases:
        prompt = messages(case)
        key = case["domain"], case["sample_id"], sha256(prompt[0]["content"].encode()).hexdigest()
        if key in expected:
            raise ValueError(f"Duplicate prior case: {key}")
        expected[key] = (case, prompt)
    done = set()
    if output.exists():
        for record in rows(output):
            key = record["domain"], record["sample_id"], record["prompt_sha256"]
            if record["reader"] != reader or key not in expected or key in done:
                raise ValueError(f"Frozen prior journal does not match inputs: {key}")
            parse_probabilities(record["response"], expected[key][0]["dimensions"], include_catch_all=True)
            done.add(key)

    async def one(key, case, prompt):
        async def sample():
            response = await complete(prompt)
            parse_probabilities(response, case["dimensions"], include_catch_all=True)
            return response
        async with limit, usage_case(usage, case, evaluator="multiturn_reader_ig"):
            try:
                response = await _with_retries(4, sample)
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                detail = str(exc) if isinstance(exc, ValueError) else ""
                print(f"{key[1]}: {type(exc).__name__} {detail[:180]}", flush=True)
                return None
            return dict(domain=key[0], sample_id=key[1], prompt_sha256=key[2], reader=reader, response=response)

    with output.open("a", buffering=1) as journal, usage_path(output).open("a", buffering=1) as usage:
        for job in asyncio.as_completed(one(key, *val) for key, val in expected.items() if key not in done):
            record = await job
            if record is not None:
                journal.write(json.dumps(record) + "\n")
                done.add((record["domain"], record["sample_id"], record["prompt_sha256"]))
    if done != expected.keys():
        raise RuntimeError(f"Frozen priors incomplete: {len(done)}/{len(expected)} in {output}")
    print(f"Frozen {len(done)} priors in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readers", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    args = parser.parse_args()
    settings = json.loads(args.readers.read_text())
    reader = (settings[0] if isinstance(settings, list) else settings)["reader"]
    with ExitStack() as resources:
        asyncio.run(freeze(reader, [row for path in args.cases for row in rows(path)], args.output, resources))
