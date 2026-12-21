"""Generate one label source for one training domain. Resume by sample ID."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from inference.openrouter import OpenRouterClient
from inference.qwen4_native import Qwen4NativeClient

from .prepare import DOMAINS, LABEL_FILES, answer, digest, load_labels, read_rows
from .teacher_prompt import REWRITE_INPUT, TEMPLATE, sample_cases, rewrite_messages


QWEN = "Qwen/Qwen4-35B-A3B"
HAIKU = "anthropic/claude-haiku-5.5"


def generate(root, domain, stage, base_url, limit=None, retry_max_tokens=None):
    folder = root / domain
    cases_path = folder / "cases.jsonl"
    cases = read_rows(cases_path)
    ids = {case["sample_id"] for case in cases}
    out = folder / f"{stage}.jsonl"
    receipt = folder / f"{stage}.inputs.json"
    haiku = stage == "haiku_distill"
    model = HAIKU if haiku else QWEN
    cap = 16384 if domain == "science" else 8192
    sources = {"cases": digest(cases_path)}
    settings = {"model": model, "reasoning_effort": "high", "max_tokens": cap,
                "temperature": None if haiku else 1.0, "top_p": None if haiku else 1.0}
    if stage == "self_distill":
        drafts_path = folder / "draft.jsonl"
        drafts = load_labels(drafts_path, ids)
        template_path = TEMPLATE
        template = template_path.read_text()
        sources.update(draft=digest(drafts_path), rewrite=digest(template_path))

    provenance = {"domain": domain, "stage": stage, "settings": settings, "sources_sha256": sources,
                  "provider": "anthropic" if haiku else base_url}
    if not haiku:
        provenance["protocol"] = "prime_qwen4_tokens"
    if stage == "self_distill":
        provenance["rewrite_input"] = REWRITE_INPUT
    if receipt.exists():
        if json.loads(receipt.read_text()) != provenance:
            raise ValueError(f"Existing label job has different inputs: {receipt}")
    else:
        if out.exists():
            raise ValueError(f"Existing labels have no input receipt: {out}")
        receipt.write_text(json.dumps(provenance, indent=2) + "\n")
    done = load_labels(out, ids, complete=False) if out.exists() else {}
    active_settings = dict(settings, max_tokens=retry_max_tokens) if done and retry_max_tokens else settings
    if limit is not None:
        selected = sample_cases(cases, limit)
    elif stage == "draft":
        priority = sample_cases(cases, 128)
        prioritized = {x["sample_id"] for x in priority}
        selected = priority + [case for case in cases if case["sample_id"] not in prioritized]
    else:
        selected = cases
    pending = [case for case in selected if case["sample_id"] not in done]
    if not pending:
        return

    client = (OpenRouterClient(providers=("anthropic",), max_connections=64) if haiku else
              Qwen4NativeClient(base_url, tokenizer=QWEN, max_model_len=49152, timeout=1800))

    def label(case):
        messages = case["messages"]
        if stage == "self_distill":
            messages = rewrite_messages(template, case, drafts[case["sample_id"]])
        response = client.chat(messages=messages, **active_settings)
        raw = response.response_json
        finish = raw["choices"][0]["finish_reason"]
        if finish not in ("stop", "end_turn"):
            raise ValueError(f"{case['sample_id']} did not finish normally: {finish}")
        return {"sample_id": case["sample_id"], "text": answer(response.raw_text), "finish": finish,
                "model": raw.get("model"), "provider": raw.get("provider"), "response_id": raw.get("id"),
                "usage": raw.get("usage"), "max_output_tokens": active_settings["max_tokens"]}

    failed = []
    with client.client, out.open("a", buffering=1) as journal, ThreadPoolExecutor(max_workers=64) as pool:
        if not haiku and not done:
            # Verify a real generation before submitting thousands of requests.
            first = label(pending.pop(0))
            journal.write(json.dumps(first, ensure_ascii=False) + "\n")
        futures = {pool.submit(label, case): case["sample_id"] for case in pending}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as exc:
                failed.append((futures[future], str(exc)))
            else:
                journal.write(json.dumps(row, ensure_ascii=False) + "\n")
    if failed:
        raise RuntimeError(f"{len(failed)} incomplete labels in {out}; first failures: {failed[:3]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("stage", choices=LABEL_FILES)
    parser.add_argument("--base-url", help="Frozen Qwen 4 vLLM URL ending in /v1")
    parser.add_argument("--limit", type=int, help="Limit the number of drafts")
    parser.add_argument("--retry-max-tokens", type=int, help="Output budget for missing Qwen labels in a partial journal")
    args = parser.parse_args()
    if args.limit is not None and (args.stage != "draft" or args.limit < 1):
        parser.error("--limit requires a positive draft cohort size")
    if args.stage != "haiku_distill" and not args.base_url:
        parser.error("--base-url is required for Qwen 4 generation")
    if args.retry_max_tokens is not None and (args.stage == "haiku_distill" or args.retry_max_tokens < 1):
        parser.error("--retry-max-tokens requires a positive Qwen generation budget")
    generate(args.root, args.domain, args.stage, args.base_url, args.limit, args.retry_max_tokens)
