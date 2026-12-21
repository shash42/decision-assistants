"""Source datasets and model settings for each domain."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from curation.domains.news import NEWS_CRITERIA, NEWS_RUBRIC_VERSION, build_news_questions, parse_news_questions, verify_news_question
from curation.domains.reddit import (
    REDDIT_CRITERIA, REDDIT_RUBRIC_VERSION, build_reddit_questions, parse_reddit_questions, verify_reddit_question,
)
from curation.domains.science import (
    MULTIPLE_PLAUSIBLE, SCIENCE_VARIANTS, build_science_questions, science_criteria, science_variant_writes_reasoning,
    verify_science_question,
)
from curation.sources.domains.science import PaperLoader, PaperSpec
from curation.domains.science import parse_open_extraction_response
from curation.sources.domains.news import corpus_articles
from curation.sources.domains.reddit import RedditUpdatePost
from curation.sources.jsonl import read_rows
from curation.question_writer import MAX_OPEN_QUESTIONS


@dataclass(frozen=True)
class Model:
    name: str
    effort: str
    max_tokens: int
    temperature: float | None = None  # the Anthropic API ignores sampling settings
    top_p: float | None = None


CHECKER = Model("claude-sonnet-5-5", "high", 32_000)  # steps 2-4 for every domain


@dataclass(frozen=True)
class Domain:
    name: str
    generator: Model
    rubric_version: str
    criteria: tuple
    load_sources: Callable[[Any], list[dict]]  # argparse namespace -> [{"source_id", ...}]
    generation_messages: Callable[[dict], list[dict]]
    parse_generation: Callable[[str, dict], list[dict]]  # raw text, source -> [] or [item]
    rubric_messages: Callable[[dict, dict, int], list[dict]]  # source, item, question index
    forecast_heading: str  # the line before the background in the forecast prompt; {date} is filled in
    resolution_sources: Callable[[dict], str] | None  # News searches for sources in the resolver call
    fallback_generator: Model | None = None


# Reddit -----------------------------------------------------------------------------------------------------------

def reddit_sources(args: Any) -> list[dict]:
    if not args.reddit_posts:
        raise SystemExit("--domain reddit needs --reddit-posts")
    return [{"source_id": row["post_id"], "source_run": row.get("source_run"), "post": row["post"]}
            for row in read_rows(args.reddit_posts.expanduser())]


def reddit_post(source: dict) -> RedditUpdatePost:
    return RedditUpdatePost.from_row(source["post"])


def reddit_resolution_sources(source: dict) -> str:
    post = reddit_post(source)
    documents = {"title": post.title, "original_date": post.original_date, "original_text": post.original_text,
                 "updates": [{key: update[key] for key in ("label", "date", "text")} for update in post.updates]}
    if post.original_edits:
        documents["original_edits"] = post.original_edits
    return ("The full Reddit post and its updates follow. Use them as evidence of what happened, "
            "not what the poster planned or expected.\n\n"
            + json.dumps(documents, ensure_ascii=False, indent=2))


def reddit_parse(raw_text: str, source: dict) -> list[dict]:
    decisions = parse_reddit_questions(raw_text, post=reddit_post(source))
    return [{"date": d["decision_date"], "background": d["situation"], "questions": d["questions"], "parsed": d} for d in decisions]


REDDIT = Domain(
    name="reddit",
    generator=Model("claude-opus-5-5", "high", 64_000),
    rubric_version=REDDIT_RUBRIC_VERSION,
    criteria=REDDIT_CRITERIA,
    load_sources=reddit_sources,
    generation_messages=lambda source: build_reddit_questions(reddit_post(source)),
    parse_generation=reddit_parse,
    rubric_messages=lambda source, item, index: verify_reddit_question(reddit_post(source), item["parsed"], index),
    forecast_heading="Situation as of {date}:",  # the Reddit RL evaluations' minimal prompt (datasets/rl_eval_outputs)
    resolution_sources=reddit_resolution_sources,
)


# Science ----------------------------------------------------------------------------------------------------------

SCIENCE_MAX_CHARS = 400_000


def science_sources(args: Any) -> list[dict]:
    """Paper specs from ``--papers`` (a paper_outcome_qgen_v1 ``papers.jsonl``), in file order."""
    if args.paper_texts:
        return [{"source_id": paper["id"], "paper": paper} for paper in read_rows(args.paper_texts.expanduser())]
    if not args.papers:
        raise SystemExit("--domain science needs --papers or --paper-texts")
    rows = read_rows(Path(args.papers).expanduser())
    return [{"source_id": row.get("id") or PaperSpec.from_row(row).label, "spec": row} for row in rows]


@cache
def _paper_loader() -> PaperLoader:
    return PaperLoader(max_chars=SCIENCE_MAX_CHARS)


@cache
def _paper(spec_json: str) -> dict:
    return _paper_loader().load(PaperSpec.from_row(json.loads(spec_json))).to_prompt_dict()


def science_paper(source: dict) -> dict:
    if "paper" in source:
        return source["paper"]
    return _paper(json.dumps(source["spec"], sort_keys=True))


def science_parse(raw_text: str, source: dict, variant: str = MULTIPLE_PLAUSIBLE) -> list[dict]:
    generated = parse_open_extraction_response(raw_text, max_questions=MAX_OPEN_QUESTIONS, reasoning=science_variant_writes_reasoning(variant))
    if not generated["questions"]:
        return []
    paper = science_paper(source)
    return [{"date": paper.get("first_version_date") or paper.get("date"), "background": generated["background"],
             "questions": generated["questions"], "parsed": generated}]


# Science writers are selected by run configuration.
SCIENCE_GENERATORS = {
    "sol62": Model("openai/gpt-6.2-sol", "high", 50_000, temperature=1.0, top_p=0.95),
    "opus55": Model("claude-opus-5-5", "high", 50_000),
    "haiku55": Model("claude-haiku-5-5", "high", 50_000),
    "luna6": Model("openai/gpt-6-luna", "high", 50_000),
}


def science_domain(variant: str = MULTIPLE_PLAUSIBLE, generator: str = "sol62", fallback: str | None = None) -> Domain:
    """Keep the prompt and rubric fixed when using an alternate generation model."""
    if variant not in SCIENCE_VARIANTS:
        raise ValueError(f"Unknown science prompt variant {variant!r}; choose from {sorted(SCIENCE_VARIANTS)}.")
    if fallback is None and generator == "opus55":
        fallback = "sol62"
    return Domain(
        name="science",
        generator=SCIENCE_GENERATORS[generator],
        rubric_version=f"paper_verifier_v2_{variant}",
        criteria=science_criteria(variant),
        load_sources=science_sources,
        generation_messages=lambda source: build_science_questions(science_paper(source), variant=variant),
        parse_generation=lambda raw_text, source: science_parse(raw_text, source, variant),
        rubric_messages=lambda source, item, index: verify_science_question(
            science_paper(source), item["background"], item["questions"][index], index=index, questions=item["questions"], variant=variant),
        forecast_heading="Background:",
        # The reported answer plus the full paper: the answer alone left most claims unsettled (science v2, 2026-11-29).
        resolution_sources=lambda source: science_paper(source)["content"],
        fallback_generator=SCIENCE_GENERATORS[fallback] if fallback and fallback != "none" else None,
    )


SCIENCE = science_domain()


# News -------------------------------------------------------------------------------------------------------------

def news_sources(args: Any) -> list[dict]:
    """The source is an article. Search and question writing both happen in Step 1."""
    articles = read_rows(args.news_articles.expanduser()) if args.news_articles else corpus_articles(
        args.news_corpus.expanduser(), args.news_months.split(","), args.seed, min_chars=1000)
    return [{"source_id": key, "article": row} for key, row in {row["id"]: row for row in articles}.items()]


def news_parse(raw_text: str, source: dict) -> list[dict]:
    return parse_news_questions(raw_text, source["article"], source["annotations"])


NEWS_GENERATORS = {"sol62": "openai/gpt-6.2-sol", "opus55": "anthropic/claude-opus-5.5",
                   "haiku55": "anthropic/claude-haiku-5.5"}


def news_domain(generator: str = "sol62") -> Domain:
    return Domain(
        name="news",
        generator=Model(NEWS_GENERATORS[generator], "high", 64_000),
        rubric_version=NEWS_RUBRIC_VERSION,
        criteria=NEWS_CRITERIA,
        load_sources=news_sources,
        generation_messages=lambda source: build_news_questions(source["article"], sol_coverage=generator == "sol62"),
        parse_generation=news_parse,
        rubric_messages=lambda source, item, index: verify_news_question(
            source["article"], item["parsed"], index, source.get("citations", source.get("reports", []))),
        forecast_heading="Situation as of {date}:",
        resolution_sources=None,
    )


NEWS = news_domain()
DOMAINS = {d.name: d for d in (REDDIT, SCIENCE, NEWS)}
