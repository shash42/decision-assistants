"""Read dated CCNews-style article JSONL files for news question generation."""

from __future__ import annotations

import json
import hashlib
import unicodedata
import subprocess
import random
from html.parser import HTMLParser

import httpx
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


DEDUP_VERSION = "nfkc_casefold_whitespace_v1"


@dataclass(frozen=True)
class Article:
    """One article plus enough source metadata to audit extraction runs."""

    article_path: Path
    line_number: int
    article_id: str
    title: str
    source: str
    date: str
    date_publish: str | None
    url: str | None
    content: str
    dedup: dict | None = None

    @classmethod
    def from_row(cls, row: dict, *, article_path: Path, line_number: int) -> "Article":
        date_publish = row.get("date_publish")
        url = row.get("url")
        return cls(
            article_path=article_path,
            line_number=line_number,
            article_id=str(row.get("id") or f"{article_path}:{line_number}"),
            title=str(row.get("title") or ""),
            source=str(row.get("source") or ""),
            date=str(row.get("date") or ""),
            date_publish=str(date_publish) if date_publish else None,
            url=str(url) if url else None,
            content=str(row.get("content") or ""),
            dedup=row.get("dedup"),
        )

    def to_prompt_dict(self) -> dict[str, str | int | None]:
        return {
            "id": self.article_id,
            "title": self.title,
            "source": self.source,
            "date": self.date,
            "date_publish": self.date_publish,
            "url": self.url,
            "content": self.content,
        }

    def to_output_metadata(self) -> dict:
        return {
            "article_path": str(self.article_path),
            "line_number": self.line_number,
            "article_id": self.article_id,
            "title": self.title,
            "source": self.source,
            "date": self.date,
            "date_publish": self.date_publish,
            "url": self.url,
            **({"dedup": self.dedup} if self.dedup is not None else {}),
        }


def corpus_articles(corpus: Path, months: list[str], seed: int, min_chars: int = 0) -> list[dict]:
    """Every corpus row published in ``months`` (YYYY-MM, by ``date_publish``, else ``date``) with at least ``min_chars`` of
    text (short items such as video captions cannot carry a decision), shuffled with ``seed``."""
    import pyarrow.parquet as pq

    rows = []
    for path in sorted(corpus.glob("*/*/*/articles_b*.parquet")):
        for row in pq.read_table(path).to_pylist():
            row = {k: (None if v is None or str(v) == "None" else str(v)) for k, v in row.items()}
            if (row.get("date_publish") or row.get("date") or "")[:7] in months and len((row.get("content") or "").strip()) >= min_chars:
                rows.append({**row, "_path": str(path)})
    rows.sort(key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    return rows


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def article_path_for_date(base: str | Path, day: date) -> Path:
    base_path = Path(base).expanduser()
    return base_path / f"{day.year}" / f"{day.month:02d}" / f"{day.day:02d}" / "articles.jsonl"


def iter_dates(start_date: date, end_date: date) -> Iterator[date]:
    if end_date < start_date:
        raise ValueError(f"end date {end_date} is before start date {start_date}")

    current = start_date
    while current <= end_date:
        yield current
        current += timedelta(days=1)


def iter_articles(
    articles_base: str | Path,
    *,
    start_date: date,
    end_date: date,
) -> Iterator[Article]:
    """Yield articles chronologically, preserving JSONL line order per day."""

    for day in iter_dates(start_date, end_date):
        path = article_path_for_date(articles_base, day)
        if not path.exists():
            continue

        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                article = Article.from_row(row, article_path=path, line_number=line_number)
                if not article.content.strip():
                    continue
                yield article


def select_unique_articles(
    articles: Iterable[Article], *, start_date: date, end_date: date,
) -> list[Article]:
    """Filter publication dates and dedup bodies before sampling; preserve model text.

    Groups cover this candidate pool, not the entire corpus. Output group order
    follows first occurrence; representatives use publication date then ID.
    """
    if end_date < start_date:
        raise ValueError("end_date must not precede start_date")
    groups = {}
    seen_ids = set()
    for article in articles:
        try:
            published = datetime.fromisoformat(article.date_publish or "").date()
        except ValueError:
            continue
        if not start_date <= published <= end_date:
            continue
        normalized = unicodedata.normalize("NFKC", article.content).casefold()
        normalized = " ".join(normalized.replace("\ufeff", "").replace("\u00ad", "").split())
        if not normalized or article.article_id in seen_ids:
            continue
        seen_ids.add(article.article_id)
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        rank = (published, article.article_id)
        alias = {"article_id": article.article_id, "url": article.url}
        if digest not in groups:
            groups[digest] = [rank, article, [alias]]
        else:
            group = groups[digest]
            group[2].append(alias)
            if rank < group[0]:
                group[0], group[1] = rank, article
    selected = []
    for digest, (_, article, aliases) in groups.items():
        selected.append(replace(article, dedup={
            "group_id": digest, "normalization_version": DEDUP_VERSION,
            "group_size": len(aliases),
            "aliases": sorted((a for a in aliases if a['article_id'] != article.article_id),
                              key=lambda a: a['article_id']),
        }))
    return selected


class DocumentText(HTMLParser):
    """Keep document text without selecting, summarizing or truncating passages."""
    def __init__(self):
        super().__init__()
        self.hidden = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.hidden += 1
        if tag in ('p', 'div', 'br', 'li', 'h1', 'h2', 'h3', 'tr'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style'):
            self.hidden = max(0, self.hidden - 1)
        if tag in ('p', 'div', 'li', 'h1', 'h2', 'h3', 'tr'):
            self.parts.append('\n')

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)



def download_article(url: str, cache_root: Path) -> dict:
    """Cache original bytes, full extracted text and fetch metadata for one URL."""
    key = hashlib.sha256(url.encode()).hexdigest()
    folder = cache_root / key
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / 'metadata.json'
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    metadata = dict(source_url=url, fetched_at=datetime.now(UTC).isoformat(), key=key)
    try:
        with httpx.Client(follow_redirects=True, timeout=30) as client:
            response = client.get(url)
        metadata.update(final_url=str(response.url), status_code=response.status_code,
                        content_type=response.headers.get('content-type', ''))
        (folder / 'original').write_bytes(response.content)
        metadata['sha256'] = hashlib.sha256(response.content).hexdigest()
        response.raise_for_status()
        if response.content.startswith(b'%PDF'):
            subprocess.run(['pdftotext', str(folder/'original'), str(folder/'text.txt')],
                           check=True, capture_output=True, timeout=30)
            metadata['extraction'] = 'pdftotext'
        elif 'html' in metadata['content_type']:
            parser = DocumentText()
            parser.feed(response.text)
            (folder/'text.txt').write_text(''.join(parser.parts).strip())
            metadata['extraction'] = 'HTML text excluding script/style; includes navigation'
        elif metadata['content_type'].startswith('text/plain'):
            (folder/'text.txt').write_text(response.text)
            metadata['extraction'] = 'plain text'
        else:
            metadata['error'] = 'Unsupported content type'
        if (folder/'text.txt').exists() and (folder/'text.txt').read_text().strip():
            metadata['text_path'] = str(folder/'text.txt')
        elif 'error' not in metadata:
            metadata['error'] = 'Empty extracted document'
    except (httpx.HTTPError, OSError, subprocess.SubprocessError) as exc:
        metadata['error'] = f'{type(exc).__name__}: {exc}'
    temp = folder/'metadata.tmp'
    temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    temp.replace(meta_path)
    return metadata


def article_source(article: Mapping[str, Any]) -> dict[str, str]:
    """What the generator and verifier see of a corpus article (``shash42/forecast-news`` row)."""
    return {"title": article["title"] or "", "source": article["source"] or "",
            "published": article.get("date_publish") or article["date"], "text": article["content"] or ""}
