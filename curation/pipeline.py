"""Generate questions, verify them, write blind MCQs and resolve them against evidence."""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from calendar import monthrange
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any


from curation.mcq_writer import claims_prompt, parse_claims
from curation.mcq_verifier import (
    AUDIT_VERSION,
    CATCH_ALL,
    LABEL_LETTERS,
    audit_label_prompt,
    parse_audit_labels,
)
from .domains_config import CHECKER, DOMAINS, NEWS_GENERATORS, SCIENCE_GENERATORS, Domain, Model, news_domain, science_domain

from inference.anthropic_chat import AnthropicRefusal, client_for, cost_usd, is_anthropic_model
from inference.openrouter import OpenRouterClient, providers_for
from inference.parallel_search_budget import DEFAULT_SEARCHES_PER_REQUEST
from curation.domains.news import NEWS_NON_EVENT_CHECK
from curation.domains.science import MULTIPLE_PLAUSIBLE, SCIENCE_VARIANTS
from curation.parsing import parse_final_json_object
from curation.question_verifier import rubric_verdict
from curation.sources.jsonl import read_rows

STEPS = {1: "generation", 2: "rubric", 3: "claims", 4: "audit_label"}
NEWS_NON_EVENT_STEP = "news_non_event_check"
NEWS_SEARCH = [{"type": "openrouter:web_search", "parameters": {
    "engine": "parallel", "mode": "fast", "max_uses": DEFAULT_SEARCHES_PER_REQUEST}}]
NEWS_CHECKER = replace(CHECKER, name="anthropic/claude-sonnet-5.5")
REVIEW_MODELS = {"sonnet55": CHECKER, "sol62": replace(CHECKER, name=SCIENCE_GENERATORS["sol62"].name)}


def read(path: Path) -> list[dict]:
    return read_rows(path) if path.exists() else []


def question_rows(source_id: str, item: dict) -> list[dict]:
    """One row per question of a source's item; ids are ``<source_id>:<index>``."""
    texts = [q["question"].strip() for q in item["questions"]]
    return [{"sample_id": f"{source_id}:{i}", "source_id": source_id, "index": i, "date": item["date"], "background": item["background"].strip(),
             "question": q["question"].strip(), "answer": q["answer"].strip(), "alternative": q.get("alternative"), "resolution_date": q.get("resolution_date"),
             "others": [t for k, t in enumerate(texts) if k != i]} for i, q in enumerate(item["questions"])]


def situation(row: dict) -> str:
    """What the claim writer and auditor see: the background, then the question."""
    return f"{row['background']}\n\n{row['question']}"


def checked_reply(send, messages, parse, *, failed=0, record_failure=None):
    """Retry only replies that the parser cannot use, not valid rejections or partial results."""
    delays = (0, 10, 20)
    if failed >= len(delays):
        raise ValueError("Format retry limit exhausted (three attempts)")
    original = messages
    for attempt in range(failed, len(delays)):
        if delay := delays[attempt]:
            time.sleep(delay)
        response = send(messages)
        try:
            return parse(response)
        except ValueError as exc:
            if record_failure is not None:
                record_failure(str(exc))
            if attempt == len(delays) - 1:
                raise
            last = original[-1]
            correction = f"\n\nThe previous reply failed validation: {exc} Return valid JSON matching the requested format."
            messages = [*original[:-1], {**last, "content": last["content"] + correction}]


NOTHING = re.compile(r"\b(no change|nothing|unchanged|stays? the same|remains? the same|no (real |lasting |noticeable )?(effect|difference|response|reaction))\b", re.IGNORECASE)
PAST = re.compile(r"^(did|was|were|had|how did|what did|why did|who did)\b", re.IGNORECASE)


def claim_checks(kept: list[dict]) -> dict:
    """Text checks for claim leaks found in earlier Reddit and science claims (no model calls), each with its chance level:
    the true option being the longest, a "nothing changes" option being true, yes/no claims resolving "yes", past-tense
    claim questions, and claims mentioning an update."""
    n = len(kept) or 1
    with_nothing = [d for d in kept if any(NOTHING.search(o) for o in d["levels"])]
    yes_no = [d for d in kept if len(d["levels"]) == 2 and {o.strip().lower().rstrip(".") for o in d["levels"]} <= {"yes", "no"}]
    return {"claims_kept": len(kept),
            "truth_longest": round(sum(len(d["truth"]) == max(map(len, d["levels"])) for d in kept) / n, 3),
            "truth_longest_chance": round(sum(1 / len(d["levels"]) for d in kept) / n, 3),
            "nothing_option_claims": len(with_nothing),
            "nothing_true": round(sum(bool(NOTHING.search(d["truth"])) for d in with_nothing) / (len(with_nothing) or 1), 3),
            "nothing_true_chance": round(sum(1 / len(d["levels"]) for d in with_nothing) / (len(with_nothing) or 1), 3),
            "yes_no_claims": len(yes_no), "yes_no_true_yes": sum(d["truth"].strip().lower().startswith("yes") for d in yes_no),
            "past_tense_claims": sum(bool(PAST.search(d["claim"].strip())) for d in kept),
            "update_wording": sum(bool(re.search(r"\bupdate", " ".join([d["claim"], *d["levels"]]), re.IGNORECASE)) for d in kept)}


class Pipeline:
    def __init__(self, domain: Domain, out: Path, *, openrouter=False, rubric_model: Model = CHECKER,
                 writer_model: Model = CHECKER, audit_model: Model = CHECKER,
                 news_decision_window: tuple[date, date] | None = None, news_effect_cutoff: str | None = None):
        self.domain, self.out, self.lock = domain, out, threading.Lock()
        self.openrouter = openrouter
        self.news_decision_window = news_decision_window
        self.news_effect_cutoff = news_effect_cutoff
        self.effect_rule = (
            f"\n\nOnly use effects that could be resolved from public evidence on or before {news_effect_cutoff}. "
            "Exclude later developments from reference answers, including revisions."
            if news_effect_cutoff else ""
        )
        self.rubric_model = rubric_model
        self.writer_model = writer_model
        self.audit_model = (replace(audit_model, name=NEWS_CHECKER.name)
                            if domain.name == "news" and audit_model.name == CHECKER.name else audit_model)
        self.clients: dict[tuple[str, bool], Any] = {}
        self.format_failures = Counter((r["key"], r["step"]) for r in read(out / "format_failures.jsonl"))

    def append(self, name: str, row: dict) -> None:
        with self.lock, (self.out / name).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def call(self, key: str, step: str, messages: list[dict], model: Model) -> str:
        return self.request(key, step, messages, model).raw_text

    def checked(self, key, step, send, messages, parse):
        def record(reason):
            self.append("format_failures.jsonl", {"key": key, "step": step, "reason": reason})
            self.format_failures[key, step] += 1

        return checked_reply(send, messages, parse, failed=self.format_failures[key, step], record_failure=record)

    def request(self, key: str, step: str, messages: list[dict], model: Model, *, tools: list[dict] | None = None):
        with self.lock:
            client_key = (model.name, bool(tools))
            if client_key not in self.clients:
                if self.openrouter:
                    provider = "anthropic" if is_anthropic_model(model.name) else "openai"
                    self.clients[client_key] = OpenRouterClient(providers=(provider,), max_retries=2)
                elif tools:
                    providers = providers_for(model.name)
                    if is_anthropic_model(model.name):
                        providers = ("anthropic",)
                    elif self.domain.name == "news" and step == "generation" and model.name == DOMAINS["news"].generator.name:
                        providers = ("openai",)
                    self.clients[client_key] = OpenRouterClient(providers=providers, max_retries=2)
                else:
                    self.clients[client_key] = client_for(model.name)
            client = self.clients[client_key]
        try:
            name = model.name
            if self.openrouter and name.startswith("claude-"):
                name = "anthropic/" + name.replace("-5-5", "-5.5")
            response = client.chat(model=name, messages=messages, max_tokens=model.max_tokens, temperature=model.temperature,
                                   top_p=model.top_p, reasoning_effort=model.effort, **({"tools": tools} if tools else {}))
        except AnthropicRefusal as exc:
            self.append("refusals.jsonl", {"key": key, "step": step, "model": model.name,
                                          "effort": model.effort, "category": exc.category})
            raise
        evidence = {}
        if tools:
            evidence = {"tools": tools, "http_attempts": response.attempts,
                        "provider": response.response_json.get("provider"), "request_id": response.response_json.get("id"),
                        "annotations": response.response_json["choices"][0]["message"].get("annotations") or []}
        self.append("calls.jsonl", {"key": key, "step": step, "model": model.name, "effort": model.effort, "messages": messages,
                                    "raw_text": response.raw_text, "thinking": getattr(response, "raw_reasoning", None),
                                    "usage": {k: v for k, v in (response.usage or {}).items() if not str(k).startswith("_")},
                                    **evidence})
        return response

    # Step 1
    def generation_messages(self, source: dict) -> list[dict]:
        messages = self.domain.generation_messages(source)
        if self.effect_rule:
            messages[-1]["content"] += self.effect_rule
        return messages

    def generate(self, source: dict) -> dict:
        key = source["source_id"]
        fallback_reason = None
        try:
            messages = self.generation_messages(source)
            generator = self.domain.generator
            field = "questions" if self.domain.name == "science" else "samples"

            def validate_generation(text):
                parse_final_json_object(text, field)
                return text

            if self.domain.name == "news":
                def validate_news_generation(response):
                    validate_generation(response.raw_text)
                    return response

                response = self.checked(key, "generation", lambda m: self.request(key, "generation", m, generator, tools=NEWS_SEARCH),
                                        messages, validate_news_generation)
                text = response.raw_text
                source = {**source, "annotations": response.response_json["choices"][0]["message"].get("annotations") or []}
                items = self.domain.parse_generation(text, source)
            else:
                fallback = self.domain.fallback_generator
                try:
                    text = self.checked(key, "generation", lambda m: self.call(key, "generation", m, generator),
                                        messages, validate_generation)
                    items = self.domain.parse_generation(text, source)
                    if self.domain.name == "science" and not items and fallback is not None and generator.name == SCIENCE_GENERATORS["opus55"].name:
                        # A plain empty JSON result is different from a refusal or a reply containing refusal prose.
                        envelope = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                        try:
                            data = json.loads(envelope)
                        except json.JSONDecodeError:
                            data = None
                        if isinstance(data, dict) and set(data) == {"background", "questions"} and data["questions"] == []:
                            fallback_reason = "no_questions"
                except AnthropicRefusal:
                    if fallback is None:
                        raise
                    fallback_reason = "reasoning_extraction"
                if fallback_reason is not None:
                    generator = fallback
                    text = self.checked(key, "generation", lambda m: self.call(key, "generation", m, generator),
                                        messages, validate_generation)
                    items = self.domain.parse_generation(text, source)
            row = {"source_id": key, **(items[0] if items else {"none": True}), "generator": generator.name}
        except AnthropicRefusal as exc:
            row = {"source_id": key, "refusal": exc.category or "unspecified", "generator": generator.name}
        except (RuntimeError, ValueError, OSError) as exc:
            row = {"source_id": key, "error": f"{type(exc).__name__}: {exc}"}
        if fallback_reason is not None:
            row["fallback_reason"] = fallback_reason
        self.append("generated.jsonl", row)
        return row

    # Step 2
    def grade(self, source: dict, item: dict, row: dict) -> dict:
        violations, judgments = self.checked(
            row["sample_id"], "rubric",
            lambda m: self.call(row["sample_id"], "rubric", m, self.rubric_model),
            self.domain.rubric_messages(source, item, row["index"]),
            lambda raw: rubric_verdict(raw, self.domain.criteria),
        )
        return {"sample_id": row["sample_id"], "passed": not violations, "violations": violations, "judgments": judgments}

    # Step 3
    def write_claims(self, row: dict) -> dict:
        prompt = claims_prompt(self.domain.name, row["date"], situation(row), row["others"], resolution=row.get("resolution_date")) + self.effect_rule
        claims, options, distinctions, rejected = self.checked(
            row["sample_id"], "claims",
            lambda m: self.call(row["sample_id"], "claims", m, self.writer_model),
            [{"role": "user", "content": prompt}],
            lambda raw: parse_claims(raw, forecast_date=row["date"] if self.domain.name == "news" else None,
                                     latest_cutoff=row.get("resolution_date")),
        )
        return {"sample_id": row["sample_id"], "written_claims": claims, "written_options": options,
                "forecast_distinctions": distinctions, "draft_rejections": rejected}

    def claim_audit_prompt(self, source: dict, row: dict, claims: list[str], options: list[list[str]]) -> str:
        question = situation(row)
        if self.domain.name == "news":
            question = f"Decision date: {row['date']}\n\n{question}"
        sources = self.domain.resolution_sources(source) if self.domain.resolution_sources else ""
        return audit_label_prompt(self.domain.name, question, row["answer"], claims, options,
                                  sources=sources, search_by=row.get("resolution_date")) + self.effect_rule

    def check_news_non_events(self, sample_id, claims, options, candidates, annotations):
        excerpts: dict[str, list[str]] = {}
        for annotation in annotations:
            cite = annotation.get("url_citation") or {}
            if annotation.get("type") == "url_citation" and cite.get("url") and cite.get("content"):
                texts = excerpts.setdefault(cite["url"], [])
                if cite["content"] not in texts:
                    texts.append(cite["content"])

        checks, payload = {}, {}
        for index, option, entry in candidates:
            depends = entry.get("depends_on_non_event")
            if type(depends) is not bool:
                raise ValueError(f"MCQ {index + 1} needs a boolean depends_on_non_event")
            if not depends:
                continue
            citation = entry["citation"]
            checks[index] = {"proposed_ground_truth": option, "citation": citation, "supported": False}
            if texts := excerpts.get(citation):
                payload[index] = {"question": claims[index], "options": options[index],
                                  "proposed_ground_truth": option, "cited_text": texts}

        if payload:
            prompt = NEWS_NON_EVENT_CHECK + "\n\n" + json.dumps(list(payload.values()), ensure_ascii=False)

            def validate_check(raw):
                supported = parse_final_json_object(raw, "supported")["supported"]
                if (not isinstance(supported, list) or len(supported) != len(payload)
                        or not all(type(value) is bool for value in supported)):
                    raise ValueError("Expected one boolean per non-event check")
                return supported

            model = self.audit_model
            try:
                supported = self.checked(sample_id, NEWS_NON_EVENT_STEP, lambda m: self.call(sample_id, NEWS_NON_EVENT_STEP, m, model),
                                         [{"role": "user", "content": prompt}], validate_check)
            except ValueError as exc:
                for index in payload:
                    checks[index]["format_error"] = str(exc)
                return checks
            for index, value in zip(payload, supported, strict=True):
                if type(value) is bool:
                    checks[index]["supported"] = value
                else:
                    checks[index]["format_error"] = "Expected a boolean"
        return checks

    # Step 4
    def audit_label(self, source: dict, row: dict, written: dict) -> dict:
        claims, options = written["written_claims"], written["written_options"]
        messages = [{"role": "user", "content": self.claim_audit_prompt(source, row, claims, options)}]
        if self.domain.name == "news":
            def validate_news_audit(response):
                annotations = response.response_json["choices"][0]["message"].get("annotations") or []
                urls = {(a.get("url_citation") or {}).get("url") for a in annotations if a.get("type") == "url_citation"}
                audit = parse_audit_labels(response.raw_text, "news", options, search_urls=urls,
                                           forecast_date=row["date"], reference_answer=row["answer"])
                return response.raw_text, annotations, audit

            raw, annotations, audit = self.checked(
                row["sample_id"], "audit_label",
                lambda m: self.request(row["sample_id"], "audit_label", m, self.audit_model, tools=NEWS_SEARCH),
                messages, validate_news_audit,
            )
        else:
            audit = self.checked(row["sample_id"], "audit_label", lambda m: self.call(row["sample_id"], "audit_label", m, self.audit_model),
                                 messages, lambda raw: parse_audit_labels(raw, self.domain.name, options, reference_answer=row["answer"]))
        defects, supported, resolution_dates, updated_answer = audit
        truths = [answers[0] if len(answers) == 1 else None for answers in supported]
        if self.domain.name == "news":
            truths = [truth if day and day >= row["date"] else None
                      for truth, day in zip(truths, resolution_dates, strict=True)]
            if self.news_effect_cutoff:
                for i, day in enumerate(resolution_dates):
                    if day and day > self.news_effect_cutoff:
                        truths[i], supported[i] = None, []
                        updated_answer = row["answer"]
        non_event_checks = {}
        if self.domain.name == "news":
            defects, truths, options = repair_options(defects, truths, options)
            entries = parse_final_json_object(raw, "claims")["claims"]
            candidates = [(i, truth, entries[i]) for i, truth in enumerate(truths) if truth is not None and not defects[i]]
            non_event_checks = self.check_news_non_events(
                row["sample_id"], claims, options, candidates, annotations)
            for i, check in non_event_checks.items():
                if not check["supported"]:
                    truths[i], supported[i], resolution_dates[i] = None, [], None
                    # The provisional rewrite may contain the failed ground truth option.
                    updated_answer = row["answer"]
        dimensions = [{"claim": claim, "levels": opts, "truth": truth,
                       **({"resolution_date": resolution_dates[i]} if resolution_dates else {})}
                      for i, (claim, opts, flags, truth) in enumerate(zip(claims, options, defects, truths, strict=True))
                      if not flags and truth is not None]
        return {"sample_id": row["sample_id"], "audit_version": AUDIT_VERSION, "defects": defects,
                "original_reference_answer": row["answer"], "updated_reference_answer": updated_answer,
                "supported_answers": supported, "truths": truths,
                **({"resolution_dates": resolution_dates} if resolution_dates else {}),
                **({"non_event_checks": non_event_checks} if non_event_checks else {}),
                "claims": [d["claim"] for d in dimensions], "options": [d["levels"] for d in dimensions],
                "dimensions": dimensions}


REPAIRABLE = ("unanswerable_option", "overlapping_options")


def repair_options(defects: list[list[dict]], truths: list[str | None],
                   options: list[list[str]]) -> tuple[list[list[dict]], list[str | None], list[list[str]]]:
    """A claim whose only defects are "unanswerable_option" or "overlapping_options" ones that name their option keeps the claim
    without that option. ``options`` are in the order the audit saw them. The label
    rules never make a "not reported" option the answer; a label on a removed option (possible for an overlap) becomes unsettled,
    so the claim is not kept, rather than moved to an option the labeller did not pick."""
    out_defects, out_truths, out_options = [], [], []
    for flags, truth, opts in zip(defects, truths, options, strict=True):
        letters = {d.get("option") for d in flags}
        if flags and all(d["type"] in REPAIRABLE for d in flags) and None not in letters:
            bad = {opts[LABEL_LETTERS.index(x)] for x in letters}
            remaining = [o for o in opts if o not in bad]
            if CATCH_ALL not in bad and sum(o != CATCH_ALL for o in remaining) >= 2:
                out_defects.append([])
                out_truths.append(None if truth in bad else truth)
                out_options.append(remaining)
                continue
        out_defects.append(flags)
        out_truths.append(truth)
        out_options.append(opts)
    return out_defects, out_truths, out_options


def run_stages(pipe: Pipeline, candidates: list[dict], taken: dict[str, dict], steps: set[int], *,
               workers: int, question_limit: int | None = None, usable_limit: int | None = None,
               only: set[str] | None = None) -> int:
    """Run ready work across stages in one bounded pool, resuming from the saved stage rows."""
    files = {2: "rubric.jsonl", 3: "claims.jsonl", 4: "audited.jsonl"}
    saved = {step: {r["sample_id"]: r for r in read(pipe.out / file)} for step, file in files.items()}
    generated = {r["source_id"]: r for r in read(pipe.out / "generated.jsonl") if "error" not in r}
    sources = {**{s["source_id"]: s for s in candidates}, **taken}
    pending_sources = deque(s for s in candidates if s["source_id"] not in generated and 1 in steps)
    ready = {step: deque() for step in (4, 3, 2)}
    question_count = 0
    usable_count = 0
    window = pipe.news_decision_window
    excluded = pipe.out / "excluded_decision_dates.jsonl"
    if window:
        excluded.write_text("", encoding="utf-8")

    def enqueue(row: dict) -> None:
        key = row["sample_id"]
        if only is not None and key not in only:
            return
        if 2 in steps and key not in saved[2]:
            ready[2].append(row)
        elif 3 in steps and saved[2].get(key, {}).get("passed") and key not in saved[3]:
            ready[3].append(row)
        elif 4 in steps and key in saved[3] and key not in saved[4]:
            ready[4].append(row)

    def materialize(item: dict) -> None:
        nonlocal question_count, usable_count
        key = item["source_id"]
        if key not in taken:
            taken[key] = sources[key]
            pipe.append("sources.jsonl", taken[key])
        if "questions" not in item:
            return
        sources[key] = sources[key] | item.get("evidence", {})
        for row in question_rows(key, item):
            if window and not window[0] <= date.fromisoformat(row["date"]) <= window[1]:
                pipe.append(excluded.name, {k: row[k] for k in ("sample_id", "source_id", "date")})
                continue
            pipe.append("questions.jsonl", row)
            question_count += 1
            usable_count += bool(saved[4].get(row["sample_id"], {}).get("dimensions"))
            enqueue(row)

    # Rebuild the question index on resume, including generation recorded before an interruption.
    (pipe.out / "questions.jsonl").write_text("", encoding="utf-8")
    for item in generated.values():
        materialize(item)

    attempted, failed = Counter(), Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        while True:
            while len(active) < workers:
                # Prefer completing questions already in flight before admitting more sources.
                stage = next((step for step, queue in ready.items() if queue), 1)
                if stage == 1:
                    if (not pending_sources or (question_limit is not None and question_count >= question_limit)
                            or (usable_limit is not None and usable_count >= usable_limit)):
                        break
                    row = pending_sources.popleft()
                    key = row["source_id"]
                    if key not in taken:
                        pipe.append("sources.jsonl", row)
                        taken[key] = row
                    future = pool.submit(pipe.generate, row)
                else:
                    row = ready[stage].popleft()
                    key = row["sample_id"]
                    source_id = row["source_id"]
                    if stage == 2:
                        future = pool.submit(pipe.grade, sources[source_id], generated[source_id], row)
                    elif stage == 3:
                        future = pool.submit(pipe.write_claims, row)
                    else:
                        future = pool.submit(pipe.audit_label, sources[source_id], row, saved[3][key])
                active[future] = (stage, key, row)
                attempted[stage] += 1
            if not active:
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                stage, key, row = active.pop(future)
                try:
                    result = future.result()
                except (RuntimeError, ValueError, OSError) as exc:
                    failed[stage] += 1
                    print(f"{STEPS[stage]} {key}: {type(exc).__name__}: {exc}", flush=True)
                    continue
                if stage == 1:
                    if "error" in result:
                        failed[stage] += 1
                        print(f"generation {key}: {result['error']}", flush=True)
                    else:
                        generated[key] = result
                        materialize(result)
                else:
                    pipe.append(files[stage], result)
                    saved[stage][key] = result
                    if stage == 4:
                        usable_count += bool(result["dimensions"])
                    else:
                        enqueue(row)

    for stage in sorted(steps):
        print(f"{STEPS[stage]}: {attempted[stage]} requested, {failed[stage]} failed", flush=True)
    return sum(failed.values())


def summarize(pipe: Pipeline) -> dict:
    domain, out = pipe.domain, pipe.out
    generated = list({g["source_id"]: g for g in read(out / "generated.jsonl")}.values())
    questions, rubric = read(out / "questions.jsonl"), {r["sample_id"]: r for r in read(out / "rubric.jsonl")}
    audited = list({a["sample_id"]: a for a in read(out / "audited.jsonl")}.values())
    drafted = read(out / "claims.jsonl")
    date_filter = {}
    if pipe.news_decision_window:
        eligible = {q["sample_id"] for q in questions}
        rubric = {key: r for key, r in rubric.items() if key in eligible}
        audited = [a for a in audited if a["sample_id"] in eligible]
        drafted = [c for c in drafted if c["sample_id"] in eligible]
        date_filter = {"news_decision_window": [d.isoformat() for d in pipe.news_decision_window],
                       "questions_outside_decision_window": len(read(out / "excluded_decision_dates.jsonl"))}
    if pipe.news_effect_cutoff:
        date_filter["news_effect_cutoff"] = pipe.news_effect_cutoff
    steps = list(STEPS.values())
    if domain.name == "news":
        steps.append(NEWS_NON_EVENT_STEP)
    per_step = {step: dict(calls=0, models=set(), input_tokens=0, output_tokens=0,
                           cost_usd=0.0, web_searches=0) for step in steps}
    receipts = out / "calls.jsonl"
    if receipts.exists():
        with receipts.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                call = json.loads(line)
                if call["step"] not in per_step:
                    continue
                usage, step = call["usage"], per_step[call["step"]]
                step["calls"] += 1
                step["models"].add(call["model"])
                step["input_tokens"] += usage.get("prompt_tokens", 0)
                step["output_tokens"] += usage.get("completion_tokens", 0)
                step["cost_usd"] += receipt_cost_usd(call)
                step["web_searches"] += (usage.get("server_tool_use_details") or {}).get("web_search_requests") or 0
    for step in per_step.values():
        step["models"] = sorted(step["models"])
        step["cost_usd"] = round(step["cost_usd"], 6)
    kept = [d for a in audited for d in a["dimensions"]]
    usable = sum(bool(a["dimensions"]) for a in audited)
    total_cost = sum(s["cost_usd"] for s in per_step.values())
    fallback = f", fallback {domain.fallback_generator.name}" if domain.fallback_generator else ""
    return {"domain": domain.name, **date_filter, "generator": f"{domain.generator.name} ({domain.generator.effort}){fallback}",
            "checker": f"{pipe.rubric_model.name} ({pipe.rubric_model.effort})",
            "mcq_writer": f"{pipe.writer_model.name} ({pipe.writer_model.effort})",
            "mcq_verifier": f"{pipe.audit_model.name} ({pipe.audit_model.effort})",
            "rubric_version": domain.rubric_version, "audit_version": AUDIT_VERSION,
            "sources": len(generated), "sources_with_questions": sum("questions" in g for g in generated),
            "generation_refusals": sum("refusal" in g for g in generated),
            "generation_errors": sum("error" in g for g in generated), "questions": len(questions),
            "rubric_graded": len(rubric), "rubric_passed": sum(r["passed"] for r in rubric.values()),
            "failures_by_criterion": dict(Counter(f"{v['criterion_number']}. {v['criterion']}" for r in rubric.values() for v in r["violations"]).most_common()),
            "audited": len(audited), "claims_written": sum(len(a["defects"]) for a in audited),
            "dropped_by_defect": dict(Counter(d["type"] for a in audited for flags in a["defects"] for d in flags)),
            "claims_unsettled": sum(t is None for a in audited for t in a["truths"]),
            "claims_multiple_supported": sum(len(answers) > 1 for a in audited for answers in a.get("supported_answers", [])),
            "claims_kept": len(kept), "catch_all_true": sum(d["truth"] == CATCH_ALL for d in kept),
            "catch_all_offered": sum(CATCH_ALL in d["levels"] for d in kept),
            "options_per_claim": round(sum(len(d["levels"]) for d in kept) / max(len(kept), 1), 2),
            "questions_with_claims": usable, "claims_drafted": sum(len(c["written_claims"]) for c in drafted),
            "draft_format_rejections": sum(len(c.get("draft_rejections", [])) for c in drafted),
            "claim_checks": claim_checks(kept), "per_step": per_step,
            "cost_usd": round(total_cost, 2), "cost_per_usable_question_usd": round(total_cost / usable, 6) if usable else None}


def receipt_cost_usd(call: dict) -> float:
    usage = call["usage"]
    cost = usage.get("cost")
    if usage.get("is_byok"):
        return (cost or 0) + ((usage.get("cost_details") or {}).get("upstream_inference_cost") or 0)
    if cost is not None:
        return cost
    return cost_usd(call["model"], usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)) or 0


def write_prompts(pipe: Pipeline, sources: dict[str, dict], out: Path) -> None:
    """Step 1's prompt for the first source; steps 2-4 (and the top-up) for the first generated question, with placeholder claims."""
    domain = pipe.domain
    generated = [g for g in read(out / "generated.jsonl") if "questions" in g]
    source = (sources[generated[0]["source_id"]] | generated[0].get("evidence", {})
              if generated else next(iter(sources.values())))
    text = [f"# 1. Generation ({domain.generator.name}, {domain.generator.effort}; {source['source_id']})\n\n"
            + "\n\n".join(m["content"] for m in pipe.generation_messages(source)).strip()]
    if generated:
        item = generated[0]
        row = question_rows(item["source_id"], item)[0]
        claims = ["<claim question written in step 3>", "<another claim question>"]
        named = ["<option a>", "<option b>", "<option c>"]
        options = [named, [*named, CATCH_ALL]]
        text += [f"# 2. Rubric ({pipe.rubric_model.name}, {pipe.rubric_model.effort}; {row['sample_id']})\n\n" + domain.rubric_messages(source, item, 0)[0]["content"].strip(),
                 f"# 3. Claims ({pipe.writer_model.name}, {pipe.writer_model.effort})\n\n" + claims_prompt(domain.name, row["date"], situation(row), row["others"], resolution=row.get("resolution_date")).strip() + pipe.effect_rule]
        auditor = pipe.audit_model
        text.append(f"# 4. Audit and labels ({auditor.name}, {auditor.effort}; placeholder claims)\n\n"
                    + pipe.claim_audit_prompt(source, row, claims, options).strip())
    else:
        text.append("Steps 2-4 need a generated question: run step 1 on one source (--limit 1 --steps 1), then --prompts-only again.")
    (out / "prompts.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    print(out / "prompts.md")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--domain", choices=sorted(DOMAINS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", default="1,2,3,4", help="Comma-separated steps to run, e.g. 3,4 on an imported run.")
    parser.add_argument("--seed", type=int, default=0, help="News corpus sampling seed.")
    parser.add_argument("--papers", type=Path, help="science: a papers.jsonl of paper specs.")
    parser.add_argument("--paper-texts", type=Path, help="science: frozen paper prompt records, instead of --papers.")
    parser.add_argument("--reddit-posts", type=Path, help="reddit: frozen post JSONL, with post_id and post.")
    parser.add_argument("--news-articles", type=Path, help="news: an article JSONL, instead of sampling the news corpus.")
    parser.add_argument("--news-corpus", type=Path, help="news: article parquet corpus.")
    parser.add_argument("--news-months", default="2026-07,2026-08,2026-09", help="news: comma-separated article publication months.")
    dates = parser.add_mutually_exclusive_group()
    dates.add_argument("--news-decision-window", type=date.fromisoformat, nargs=2, metavar=("START", "END"),
                       help="news: inclusive decision-date range. Defaults to the range spanned by --news-months.")
    dates.add_argument("--news-source-dates-only", action="store_true",
                       help="news training: retain decision dates outside the candidate article months.")
    parser.add_argument("--news-effect-cutoff", type=date.fromisoformat,
                        help="News training: inclusive effect resolution bound (default 2026-09-30).")
    parser.add_argument("--limit", type=int, help="Step 1 on at most this many sources.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--questions", type=int, help="Stop admitting sources after this many eligible questions are written.")
    target.add_argument("--usable-questions", type=int, help="Stop admitting sources after this many questions have at least one kept MCQ.")
    parser.add_argument("--only", type=Path, help="Steps 2-4 only on these question ids (one per line), e.g. a pilot.")
    parser.add_argument("--workers", type=int, default=64, help="Total concurrent work across all stages for this domain.")
    parser.add_argument("--openrouter", action="store_true", help="Use Q4 generation routes for all four stages.")
    parser.add_argument("--prompts-only", action="store_true")
    parser.add_argument("--science-variant", default=MULTIPLE_PLAUSIBLE, choices=sorted(SCIENCE_VARIANTS),
                        help="science: the paper prompt variant for steps 1-2, e.g. multiple_plausible_no_reasoning.")
    parser.add_argument("--generator", choices=sorted(SCIENCE_GENERATORS),
                        help="Step-1 model. News defaults to sol62, with opus55 and haiku55 as alternatives.")
    parser.add_argument("--fallback-generator", choices=[*sorted(SCIENCE_GENERATORS), "none"],
                        help="Science: alternate writer. Reddit: alternate for reasoning-extraction failures. 'none' disables fallback.")
    parser.add_argument("--rubric-model", choices=REVIEW_MODELS, default="sonnet55")
    parser.add_argument("--mcq-verifier-model", choices=REVIEW_MODELS, default="sonnet55")
    parser.add_argument("--effort", choices=("low", "medium", "high"), default="high",
                        help="Reasoning effort at all four stages.")
    parser.add_argument("--verifier-effort", choices=("low", "medium", "high"),
                        help="Override the effort at stages 2 and 4, for paired verification.")
    args = parser.parse_args()
    domain, out = DOMAINS[args.domain], args.out.expanduser()
    window = None
    if args.domain == "news":
        if not (args.news_articles or args.news_corpus):
            parser.error("Supply --news-articles or --news-corpus")
        window_file = out / "news_decision_window.json"
        if args.news_source_dates_only:
            window = None
        elif args.news_decision_window:
            window = tuple(args.news_decision_window)
        elif window_file.exists():
            saved_window = json.loads(window_file.read_text(encoding="utf-8"))
            if saved_window is not None:
                window = tuple(map(date.fromisoformat, saved_window))
        else:
            try:
                months = [date.fromisoformat(month + "-01") for month in args.news_months.split(",")]
            except ValueError:
                parser.error("--news-months must contain YYYY-MM values")
            start, end = min(months), max(months)
            window = start, end.replace(day=monthrange(end.year, end.month)[1])
        if window and window[0] > window[1]:
            parser.error("--news-decision-window START must not be after END")
    elif args.news_decision_window or args.news_source_dates_only or args.news_effect_cutoff:
        parser.error("News date options apply to --domain news only")
    effect_cutoff = None
    if args.domain == "news" and window is None:
        cutoff_file = out / "news_effect_cutoff.json"
        if cutoff_file.exists():
            effect_cutoff = json.loads(cutoff_file.read_text())
            if args.news_effect_cutoff and args.news_effect_cutoff.isoformat() != effect_cutoff:
                parser.error("Use a fresh output directory to change the News effect cutoff")
        elif args.news_effect_cutoff or not window_file.exists():
            effect_cutoff = (args.news_effect_cutoff or date(2026, 9, 30)).isoformat()
    elif args.news_effect_cutoff:
        parser.error("--news-effect-cutoff requires News training (--news-source-dates-only)")
    if args.domain == "science":
        domain = science_domain(args.science_variant, args.generator or "sol62", args.fallback_generator)
    else:
        if args.science_variant != MULTIPLE_PLAUSIBLE:
            parser.error("--science-variant applies to --domain science only")
        if args.domain == "news":
            if args.generator not in (None, *NEWS_GENERATORS):
                parser.error("News supports --generator sol62, opus55, or haiku55")
            if args.generator:
                domain = news_domain(args.generator)
        elif args.generator == "haiku55":
            domain = replace(domain, generator=replace(domain.generator, name=SCIENCE_GENERATORS["haiku55"].name))
        elif args.generator is not None:
            parser.error("Reddit only supports --generator haiku55 as an override")
        if args.fallback_generator:
            if args.domain != "reddit" or args.fallback_generator not in ("sol62", "none"):
                parser.error("Reddit supports sol62 or none as a fallback")
            fallback = SCIENCE_GENERATORS["sol62"] if args.fallback_generator == "sol62" else None
            domain = replace(domain, fallback_generator=fallback)
    out.mkdir(parents=True, exist_ok=True)
    if args.domain == "news":
        if effect_cutoff:
            cutoff_file.write_text(json.dumps(effect_cutoff) + "\n")
        window_file.write_text(json.dumps([d.isoformat() for d in window] if window else None) + "\n", encoding="utf-8")
    steps = {int(s) for s in args.steps.split(",")}
    if args.usable_questions is not None and (args.usable_questions < 1 or steps != set(STEPS)):
        parser.error("--usable-questions must be positive and requires steps 1–4")
    fallback = domain.fallback_generator
    domain = replace(domain, generator=replace(domain.generator, effort=args.effort),
                     fallback_generator=replace(fallback, effort=args.effort) if fallback else None)
    review_effort = args.verifier_effort or args.effort
    pipe = Pipeline(domain, out, openrouter=args.openrouter, rubric_model=replace(REVIEW_MODELS[args.rubric_model], effort=review_effort),
                    writer_model=replace(CHECKER, effort=args.effort), news_decision_window=window, news_effect_cutoff=effect_cutoff,
                    audit_model=replace(REVIEW_MODELS[args.mcq_verifier_model], effort=review_effort))
    taken = {s["source_id"]: s for s in read(out / "sources.jsonl")}
    candidates: list[dict] = []
    if 1 in steps or args.prompts_only or not taken:
        candidates = domain.load_sources(args)[: args.limit]
        sources = {**{s["source_id"]: s for s in candidates}, **taken}
    else:
        sources = taken
    if args.prompts_only:
        write_prompts(pipe, sources, out)
        return 0

    only = ({line.split()[0] for line in args.only.expanduser().read_text(encoding="utf-8").splitlines() if line.strip()}
            if args.only else None)
    errors = run_stages(pipe, candidates, taken, steps, workers=args.workers, question_limit=args.questions,
                        usable_limit=args.usable_questions, only=only)

    summary = summarize(pipe)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_step", "failures_by_criterion")}, indent=2), flush=True)
    if args.usable_questions is not None and summary["questions_with_claims"] < args.usable_questions:
        print(f"Source pool exhausted before reaching {args.usable_questions} usable questions", file=sys.stderr)
        return 1
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
