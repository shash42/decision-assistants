"""Fetch and read scientific papers (arXiv HTML) for experiment-outcome question generation."""

from __future__ import annotations

import json
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import httpx

DEFAULT_PAPER_HTML_CACHE = Path.home() / ".cache/decision-assistants/papers"


ARXIV_HTML_URL = "https://arxiv.org/html/{arxiv_id}"
AR5IV_HTML_URL = "https://ar5iv.labs.arxiv.org/html/{arxiv_id}"
ARXIV_ABS_URL = "https://arxiv.org/abs/{arxiv_id}"
ARXIV_API_URL = "https://export.arxiv.org/api/query?id_list={arxiv_id}"
ARXIV_API_DELAY_SECONDS = 3.0
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_METADATA_SOURCES = ("abs", "api")
USER_AGENT = "Decision Assistants/0.1 (paper question generation; contact via repository)"
DEFAULT_MAX_CHARS = 400_000

ARXIV_ID_PATTERN = re.compile(
    r"(?P<id>\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?P<version>v\d+)?",
)
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def default_html_cache() -> Path:
    try:
        DEFAULT_PAPER_HTML_CACHE.mkdir(parents=True, exist_ok=True)
        return DEFAULT_PAPER_HTML_CACHE
    except OSError:
        return Path.home() / ".cache" / "decision-assistants" / "arxiv_html"


class PaperLoadError(RuntimeError):
    """Raised when a paper cannot be fetched or read."""


@dataclass(frozen=True)
class FetchResult:
    status_code: int
    text: str
    final_url: str


Fetcher = Callable[[str], FetchResult]


def http_fetcher(url: str, *, timeout: float = 60.0) -> FetchResult:
    response = httpx.get(url, headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=timeout)
    return FetchResult(status_code=response.status_code, text=response.text, final_url=str(response.url))


def parse_arxiv_id(value: str) -> tuple[str, str | None]:
    """Return ``(arxiv_id, version)`` from a bare id, ``arXiv:`` id, or arxiv/ar5iv URL."""
    value = value.strip()
    value = re.sub(r"^arxiv:", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\.pdf$", "", value)
    match = ARXIV_ID_PATTERN.search(value)
    if match is None:
        raise ValueError(f"Could not find an arXiv identifier in {value!r}.")
    return match.group("id"), match.group("version")


@dataclass(frozen=True)
class PaperSpec:
    """Where to get one paper from, plus optional metadata overrides."""

    arxiv_id: str | None = None
    version: str | None = None
    url: str | None = None
    html_path: Path | None = None
    jats_path: Path | None = None  # a journal article's JATS XML (NCBI PMC / Europe PMC full text)
    overrides: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_url(cls, url: str) -> "PaperSpec":
        arxiv_id, version = parse_arxiv_id(url)
        return cls(arxiv_id=arxiv_id, version=version, url=url)

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "PaperSpec":
        arxiv_id = version = None
        html_path = Path(row["html_path"]).expanduser() if row.get("html_path") else None
        jats_path = Path(row["jats_path"]).expanduser() if row.get("jats_path") else None
        overrides = {key: row[key] for key in ("id", "title", "date", "authors") if key in row}
        if jats_path is not None:
            return cls(url=row.get("url"), jats_path=jats_path, overrides=overrides)
        source = row.get("arxiv_id") or row.get("url")
        if source:
            arxiv_id, version = parse_arxiv_id(str(source))
        if arxiv_id is None and html_path is None:
            raise ValueError("Input row needs 'arxiv_id', 'url', 'html_path' or 'jats_path'.")
        return cls(arxiv_id=arxiv_id, version=version, url=row.get("url"), html_path=html_path, overrides=overrides)

    @property
    def label(self) -> str:
        if self.arxiv_id:
            return f"{self.arxiv_id}{self.version or ''}"
        path = self.jats_path or self.html_path
        assert path is not None
        return path.stem


@dataclass(frozen=True)
class Paper:
    """One paper's text plus enough provenance to audit extraction runs."""

    paper_id: str
    source: str
    url: str | None
    html_url: str | None
    html_path: Path | None
    arxiv_id: str | None
    version: str | None
    title: str
    authors: tuple[str, ...]
    abstract: str
    date: str | None
    date_updated: str | None
    primary_category: str | None
    content: str
    content_truncated: bool = False

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "id": self.paper_id,
            "title": self.title,
            "first_version_date": self.date,
            "url": self.url,
            "content": self.content,
        }

    def to_output_metadata(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "source_type": "paper",
            "source": self.source,
            "arxiv_id": self.arxiv_id,
            "version": self.version,
            "url": self.url,
            "html_url": self.html_url,
            "html_path": str(self.html_path) if self.html_path else None,
            "title": self.title,
            "authors": list(self.authors),
            "date": self.date,
            "date_publish": self.date,
            "date_updated": self.date_updated,
            "primary_category": self.primary_category,
            "content_chars": len(self.content),
            "content_truncated": self.content_truncated,
        }


def iter_specs_from_jsonl(path: Path) -> Iterator[PaperSpec]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield PaperSpec.from_row(json.loads(line))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc


class PaperText(HTMLParser):
    """Convert LaTeXML (arXiv / ar5iv) HTML into readable plain text.

    Keeps headings, paragraphs, lists, tables (cells separated by ``|``),
    figure captions, and footnotes. Replaces MathML with its LaTeX ``alttext``.
    Drops navigation, buttons, scripts, the bibliography, and LaTeXML error
    markers. Also captures the document title and abstract separately.
    """

    SKIP_TAGS = frozenset(
        {"head", "title", "script", "style", "svg", "nav", "button", "dialog", "form", "header", "footer", "input", "textarea", "label", "object", "noscript", "img"}
    )
    SKIP_CLASSES = frozenset(
        {"ltx_bibliography", "ltx_page_logo", "ltx_page_navbar", "ltx_page_header", "ltx_page_footer", "ltx_pagination", "ltx_note_mark", "ltx_ERROR", "package-alerts", "ltx_role_newpage"}
    )
    VOID_TAGS = frozenset({"br", "img", "hr", "input", "meta", "link", "col", "wbr", "source", "area", "base"})
    BLOCK_TAGS = frozenset(
        {"p", "div", "section", "article", "li", "ul", "ol", "table", "tr", "figure", "figcaption", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "dd", "dt"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.stack: list[tuple[str, bool]] = []  # (tag, skipped)
        self.skip_depth = 0
        self.pre_depth = 0
        self.math_depth = 0
        self.math_alttext: str | None = None
        self.math_annotation: list[str] = []
        self.in_annotation = False
        self.title_parts: list[str] = []
        self.title_depth: int | None = None
        self.abstract_parts: list[str] = []
        self.abstract_depth: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        if tag == "math":
            if self.math_depth == 0:
                self.math_alttext = attributes.get("alttext")
                self.math_annotation = []
            self.math_depth += 1
            return
        if self.math_depth:
            if tag == "annotation" and (attributes.get("encoding") or "").startswith("application/x-tex"):
                self.in_annotation = True
            return
        if tag in self.VOID_TAGS:
            if tag == "br" and not self.skip_depth:
                self.parts.append("\n")
            return
        skipped = tag in self.SKIP_TAGS or bool(classes & self.SKIP_CLASSES)
        self.stack.append((tag, skipped))
        if skipped:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "h1" and "ltx_title_document" in classes and self.title_depth is None:
            self.title_depth = len(self.stack)
        if "ltx_abstract" in classes and self.abstract_depth is None:
            self.abstract_depth = len(self.stack)
        if tag in self.BLOCK_TAGS and tag != "tr":
            self.parts.append("\n")
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.parts.append("#" * int(tag[1]) + " ")
        elif tag in ("td", "th") and "ltx_eqn_cell" not in classes:
            self.parts.append(" | ")
        elif tag == "li":
            self.parts.append("- ")
        elif tag == "pre":
            self.pre_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "math":
            self.math_depth = max(0, self.math_depth - 1)
            if self.math_depth == 0 and not self.skip_depth:
                latex = (self.math_alttext or "".join(self.math_annotation)).strip()
                if latex:
                    self.parts.append(f"${latex}$")
                self.math_alttext = None
                self.math_annotation = []
            return
        if self.math_depth:
            if tag == "annotation":
                self.in_annotation = False
            return
        if tag in self.VOID_TAGS:
            return
        # Pop to the matching open tag, tolerating unclosed elements in between.
        if not any(open_tag == tag for open_tag, _ in self.stack):
            return
        while self.stack:
            open_tag, skipped = self.stack.pop()
            if skipped:
                self.skip_depth -= 1
            elif open_tag == "pre":
                self.pre_depth = max(0, self.pre_depth - 1)
            if self.title_depth is not None and len(self.stack) < self.title_depth:
                self.title_depth = -1
            if self.abstract_depth is not None and len(self.stack) < self.abstract_depth:
                self.abstract_depth = -1
            if open_tag == tag:
                break
        if not self.skip_depth and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.math_depth:
            if self.in_annotation:
                self.math_annotation.append(data)
            return
        if self.skip_depth:
            return
        if not self.pre_depth:
            data = data.replace("\n", " ")
        self.parts.append(data)
        if self.title_depth is not None and self.title_depth > 0:
            self.title_parts.append(data)
        if self.abstract_depth is not None and self.abstract_depth > 0:
            self.abstract_parts.append(data)

    @property
    def text(self) -> str:
        return normalize_text("".join(self.parts))

    @property
    def title(self) -> str:
        return normalize_text("".join(self.title_parts)).replace("\n", " ").strip()

    @property
    def abstract(self) -> str:
        abstract = normalize_text("".join(self.abstract_parts))
        return re.sub(r"^#*\s*Abstract\s*", "", abstract, flags=re.IGNORECASE).strip()


def normalize_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def html_to_text(html: str) -> PaperText:
    parser = PaperText()
    parser.feed(html)
    parser.close()
    return parser


class _AbsMeta(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, list[str]] = {}
        self._primary_depth: int | None = None
        self._depth = 0
        self.primary_subject: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "meta" and (attributes.get("name") or "").startswith("citation_"):
            self.meta.setdefault(attributes["name"], []).append(attributes.get("content") or "")
            return
        self._depth += 1
        if "primary-subject" in (attributes.get("class") or "").split() and self._primary_depth is None:
            self._primary_depth = self._depth

    def handle_endtag(self, tag: str) -> None:
        if tag == "meta":
            return
        if self._primary_depth is not None and self._depth <= self._primary_depth:
            self._primary_depth = -1
        self._depth = max(0, self._depth - 1)

    def handle_data(self, data: str) -> None:
        if self._primary_depth is not None and self._primary_depth > 0:
            self.primary_subject.append(data)


def parse_arxiv_abs_page(html: str) -> dict[str, Any]:
    """Extract metadata from an ``arxiv.org/abs/<id>`` page's ``citation_*`` meta tags."""
    parser = _AbsMeta()
    parser.feed(html)
    parser.close()
    meta = parser.meta
    if "citation_title" not in meta:
        raise PaperLoadError("arXiv abs page has no citation metadata.")

    def first(name: str) -> str | None:
        values = meta.get(name)
        return " ".join(values[0].split()) if values and values[0].strip() else None

    def to_iso(value: str | None) -> str | None:
        return value.replace("/", "-")[:10] if value else None

    subject = " ".join("".join(parser.primary_subject).split())
    category = re.search(r"\(([a-z\-]+(?:\.[A-Za-z\-]+)?)\)\s*$", subject)
    return {
        "title": first("citation_title"),
        "abstract": first("citation_abstract"),
        "date": to_iso(first("citation_date")),
        "date_updated": to_iso(first("citation_online_date")),
        "authors": [
            " ".join(reversed([part.strip() for part in author.split(",", 1)])) if "," in author else author.strip()
            for author in meta.get("citation_author", [])
        ],
        "primary_category": category.group(1) if category else None,
    }


def parse_arxiv_api(xml_text: str) -> dict[str, Any]:
    """Extract title, dates, abstract, authors, and category from an arXiv Atom feed."""
    root = ET.fromstring(xml_text)
    entry = root.find("atom:entry", ATOM_NS)
    if entry is None:
        raise PaperLoadError("arXiv API returned no entry.")
    entry_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
    if "/abs/" not in entry_id:
        title = (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").strip()
        raise PaperLoadError(f"arXiv API error: {title or 'unknown identifier'}")

    def text(path: str) -> str | None:
        value = entry.findtext(path, default=None, namespaces=ATOM_NS)
        return " ".join(value.split()) if value else None

    published = text("atom:published")
    updated = text("atom:updated")
    category = entry.find("arxiv:primary_category", ATOM_NS)
    return {
        "title": text("atom:title"),
        "abstract": text("atom:summary"),
        "date": published[:10] if published else None,
        "date_updated": updated[:10] if updated else None,
        "authors": [
            " ".join(name.text.split())
            for name in entry.findall("atom:author/atom:name", ATOM_NS)
            if name.text
        ],
        "primary_category": category.get("term") if category is not None else None,
    }


JATS_SKIP_SECTIONS = re.compile(r"(?i)^(supplementary|supporting) (information|material)")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1]


def _jats_inline(element: ET.Element) -> str:
    """An element's text with formulas reduced to their alt text and citations kept as written."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        name = _local(node.tag)
        if name == "math":
            alt = node.get("alttext")
            parts.append(f" {alt} " if alt else " [formula] ")
        elif name in ("tex-math",):
            parts.append(f" {(node.text or '').strip()} ")
        elif name == "xref" and node.get("ref-type") == "bibr":
            parts.append(f"[{''.join(node.itertext()).strip()}]")  # superscript citation numbers would run into the text
        elif name in ("fig", "table-wrap", "graphic", "inline-graphic", "media"):
            pass  # captions are written separately, after the paragraph
        else:
            parts.append(node.text or "")
            for child in node:
                walk(child)
                parts.append(child.tail or "")
            return
        parts.append("")

    walk(element)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _jats_floats(element: ET.Element, lines: list[str]) -> None:
    """Figure and table captions (and table cells) inside an element, as their own paragraphs."""
    for node in element.iter():
        name = _local(node.tag)
        if name not in ("fig", "table-wrap"):
            continue
        label = _jats_inline(node.find("label")) if node.find("label") is not None else ("Figure" if name == "fig" else "Table")
        caption = node.find("caption")
        text = _jats_inline(caption) if caption is not None else ""
        lines.append(f"{label}: {text}".strip())
        if name == "table-wrap":
            for row in node.iter():
                if _local(row.tag) == "tr":
                    cells = [_jats_inline(cell) for cell in row if _local(cell.tag) in ("td", "th")]
                    lines.append(" | ".join(cells))


def _jats_section(section: ET.Element, depth: int, lines: list[str]) -> None:
    title_node = section.find("title")
    title = _jats_inline(title_node) if title_node is not None else ""
    if title and JATS_SKIP_SECTIONS.match(title):
        return
    if title:
        lines.append("#" * min(depth, 6) + " " + title)
    for child in section:
        name = _local(child.tag)
        if name == "sec":
            _jats_section(child, depth + 1, lines)
        elif name in ("p", "list", "disp-quote", "disp-formula", "statement"):
            text = _jats_inline(child)
            if text:
                lines.append(text)
            _jats_floats(child, lines)
        elif name in ("fig", "table-wrap", "fig-group"):
            _jats_floats(child, lines)


def jats_to_text(xml: str) -> dict[str, Any]:
    """Title, authors, abstract, first subject and readable body text from a JATS article."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        # Undeclared namespace prefixes (mml:, xlink:) in some exports: drop the prefixes and retry.
        root = ET.fromstring(re.sub(r"(</?|\s)[A-Za-z]+:(?=[A-Za-z])", r"\1", xml))
    if _local(root.tag) != "article":
        root = next(node for node in root.iter() if _local(node.tag) == "article")
    meta = next((node for node in root.iter() if _local(node.tag) == "article-meta"), None)

    def first(parent: ET.Element | None, name: str) -> ET.Element | None:
        return next((node for node in parent.iter() if _local(node.tag) == name), None) if parent is not None else None

    title_node = first(meta, "article-title")
    authors = []
    for contrib in (meta.iter() if meta is not None else ()):
        if _local(contrib.tag) == "contrib" and contrib.get("contrib-type") == "author":
            name = first(contrib, "name")
            if name is not None:
                authors.append(" ".join(filter(None, [(first(name, "given-names").text if first(name, "given-names") is not None else ""),
                                                      (first(name, "surname").text if first(name, "surname") is not None else "")])))
    abstracts = [node for node in (meta.iter() if meta is not None else ()) if _local(node.tag) == "abstract"
                 and node.get("abstract-type") not in ("graphical", "teaser", "toc")]
    abstract = "\n".join(_jats_inline(p) for a in abstracts for p in a.iter() if _local(p.tag) == "p")
    subject_node = first(first(meta, "subj-group"), "subject")
    lines: list[str] = []
    body = first(root, "body")
    if body is not None:
        for child in body:
            name = _local(child.tag)
            if name == "sec":
                _jats_section(child, 2, lines)
            elif name in ("p", "list", "disp-formula"):
                text = _jats_inline(child)
                if text:
                    lines.append(text)
                _jats_floats(child, lines)
            elif name in ("fig", "table-wrap", "fig-group"):
                _jats_floats(child, lines)
    title = _jats_inline(title_node) if title_node is not None else ""
    content = "\n\n".join(([f"# {title}"] if title else []) + (["## Abstract", abstract] if abstract else []) + lines)
    return {"title": title, "authors": authors, "abstract": abstract,
            "subject": _jats_inline(subject_node) if subject_node is not None else None, "content": content}


class PaperLoader:
    """Load papers from arXiv (with on-disk caching) or local HTML files."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = DEFAULT_PAPER_HTML_CACHE,
        fetcher: Fetcher = http_fetcher,
        fetch_delay: float = ARXIV_API_DELAY_SECONDS,
        max_chars: int | None = DEFAULT_MAX_CHARS,
        metadata_sources: tuple[str, ...] = DEFAULT_METADATA_SOURCES,
        max_retries: int = 3,
        retry_backoff: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        unknown = set(metadata_sources) - {"abs", "api"}
        if unknown:
            raise ValueError(f"Unknown metadata sources: {sorted(unknown)}; use 'abs' and/or 'api'.")
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self.fetcher = fetcher
        self.fetch_delay = fetch_delay
        self.max_chars = max_chars
        self.metadata_sources = tuple(metadata_sources)
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.sleep = sleep
        self._last_fetch: float | None = None
        # One loader is shared by the batch runner's paper workers; the lock
        # makes the delay hold across threads rather than per thread.
        self._fetch_lock = threading.Lock()

    def load(self, spec: PaperSpec) -> Paper:
        if spec.jats_path is not None:
            return self._load_jats(spec)
        if spec.html_path is not None:
            html = spec.html_path.read_text(encoding="utf-8", errors="replace")
            source, html_url, html_path = "file", None, spec.html_path
        else:
            assert spec.arxiv_id is not None
            html, html_url, source, html_path = self._load_html(spec)

        parsed = html_to_text(html)
        metadata: dict[str, Any] = {
            "title": parsed.title or None,
            "abstract": parsed.abstract,
            "authors": [],
            "date": None,
            "date_updated": None,
            "primary_category": None,
        }
        if spec.arxiv_id and self.metadata_sources:
            try:
                metadata.update({k: v for k, v in self._load_metadata(spec.arxiv_id).items() if v})
            except PaperLoadError:
                if not spec.overrides.get("date"):
                    raise
        metadata.update({k: v for k, v in spec.overrides.items() if k != "id"})

        content = parsed.text
        truncated = False
        if self.max_chars is not None and len(content) > self.max_chars:
            content = content[: self.max_chars]
            truncated = True
        if not content.strip():
            raise PaperLoadError(f"{spec.label}: no readable text extracted from HTML.")

        version = spec.version
        if html_url:
            _, version = parse_arxiv_id(html_url)
        if version is None and spec.arxiv_id:
            stamp = re.search(rf"arXiv:{re.escape(spec.arxiv_id)}(v\d+)", html)
            version = stamp.group(1) if stamp else None
        paper_id = str(spec.overrides.get("id") or spec.arxiv_id or spec.label)
        return Paper(
            paper_id=paper_id,
            source=source,
            url=spec.url or (ARXIV_ABS_URL.format(arxiv_id=spec.arxiv_id) if spec.arxiv_id else None),
            html_url=html_url,
            html_path=html_path,
            arxiv_id=spec.arxiv_id,
            version=version,
            title=str(metadata.get("title") or paper_id),
            authors=tuple(metadata.get("authors") or ()),
            abstract=str(metadata.get("abstract") or ""),
            date=metadata.get("date"),
            date_updated=metadata.get("date_updated"),
            primary_category=metadata.get("primary_category"),
            content=content,
            content_truncated=truncated,
        )

    def _load_jats(self, spec: PaperSpec) -> Paper:
        """A journal article from its JATS XML: front matter for metadata, the body (with figure and table
        captions) as content. Back matter (references, acknowledgements, availability and other notes) is left out."""
        assert spec.jats_path is not None
        parsed = jats_to_text(spec.jats_path.read_text(encoding="utf-8", errors="replace"))
        content, truncated = parsed["content"], False
        if self.max_chars is not None and len(content) > self.max_chars:
            content, truncated = content[: self.max_chars], True
        if not content.strip():
            raise PaperLoadError(f"{spec.label}: no readable text extracted from JATS.")
        paper_id = str(spec.overrides.get("id") or spec.label)
        return Paper(
            paper_id=paper_id,
            source="jats",
            url=spec.url,
            html_url=None,
            html_path=spec.jats_path,
            arxiv_id=None,
            version=None,
            title=str(spec.overrides.get("title") or parsed["title"] or paper_id),
            authors=tuple(spec.overrides.get("authors") or parsed["authors"]),
            abstract=parsed["abstract"],
            date=spec.overrides.get("date"),
            date_updated=None,
            primary_category=parsed["subject"],
            content=content,
            content_truncated=truncated,
        )

    def _cache_path(self, name: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / name.replace("/", "_")

    def _write_cache(self, path: Path, text: str) -> bool:
        """Disable caching if the directory is unwritable."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"Paper HTML cache disabled ({self.cache_dir}): {exc}", file=sys.stderr)
            self.cache_dir = None
            return False
        return True

    def _polite_fetch(self, url: str) -> FetchResult:
        """Fetch with the configured inter-request delay, retrying rate limits and 5xx.

        Thread-safe: concurrent callers are spaced ``fetch_delay`` apart.
        """
        for attempt in range(self.max_retries + 1):
            with self._fetch_lock:
                if self._last_fetch is not None and self.fetch_delay > 0:
                    elapsed = time.monotonic() - self._last_fetch
                    if elapsed < self.fetch_delay:
                        self.sleep(self.fetch_delay - elapsed)
                try:
                    result = self.fetcher(url)
                except httpx.TransportError as exc:
                    # A dropped connection or handshake timeout is retried like a
                    # 5xx; if it persists, the paper fails, not the whole run.
                    result = None
                    error = exc
                self._last_fetch = time.monotonic()
            if result is None:
                if attempt == self.max_retries:
                    raise PaperLoadError(f"{url}: network error after {attempt + 1} attempts: {error}")
            elif result.status_code not in RETRYABLE_STATUS_CODES or attempt == self.max_retries:
                return result
            self.sleep(self.retry_backoff * 2**attempt)
        raise AssertionError("unreachable")

    def _load_html(self, spec: PaperSpec) -> tuple[str, str, str, Path | None]:
        requested = f"{spec.arxiv_id}{spec.version or ''}"
        html_path = self._cache_path(f"{requested}.html")
        meta_path = self._cache_path(f"{requested}.meta.json")
        if html_path is not None and html_path.exists() and meta_path is not None and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return html_path.read_text(encoding="utf-8"), meta["html_url"], meta["source"], html_path

        attempts = [("arxiv", ARXIV_HTML_URL.format(arxiv_id=requested))]
        if spec.version is None:
            attempts.append(("ar5iv", AR5IV_HTML_URL.format(arxiv_id=spec.arxiv_id)))
        failures = []
        for source, url in attempts:
            result = self._polite_fetch(url)
            if result.status_code == 200 and "ltx_page_main" in result.text:
                if html_path is not None and meta_path is not None:
                    meta = json.dumps(
                        {
                            "requested_url": url,
                            "html_url": result.final_url,
                            "source": source,
                            "fetched_at": datetime.now(UTC).isoformat(),
                        }
                    )
                    if not (self._write_cache(html_path, result.text) and self._write_cache(meta_path, meta)):
                        html_path = None
                return result.text, result.final_url, source, html_path
            failures.append(f"{url} -> HTTP {result.status_code}")
        raise PaperLoadError(f"{requested}: no HTML rendering available ({'; '.join(failures)}).")

    def _load_metadata(self, arxiv_id: str) -> dict[str, Any]:
        """Try each configured metadata source in order; raise if all fail."""
        errors = []
        for source in self.metadata_sources:
            try:
                if source == "abs":
                    return self._load_abs_metadata(arxiv_id)
                return self._load_api_metadata(arxiv_id)
            except PaperLoadError as exc:
                errors.append(str(exc))
        raise PaperLoadError(f"{arxiv_id}: metadata unavailable ({'; '.join(errors)}).")

    def _load_cached_text(self, name: str, url: str, *, label: str) -> str:
        path = self._cache_path(name)
        if path is not None and path.exists():
            return path.read_text(encoding="utf-8")
        result = self._polite_fetch(url)
        if result.status_code != 200:
            raise PaperLoadError(f"{label} returned HTTP {result.status_code}.")
        if path is not None:
            self._write_cache(path, result.text)
        return result.text

    def _load_abs_metadata(self, arxiv_id: str) -> dict[str, Any]:
        html = self._load_cached_text(
            f"{arxiv_id}.abs.html", ARXIV_ABS_URL.format(arxiv_id=arxiv_id), label="arXiv abs page"
        )
        return parse_arxiv_abs_page(html)

    def _load_api_metadata(self, arxiv_id: str) -> dict[str, Any]:
        xml_text = self._load_cached_text(
            f"{arxiv_id}.api.xml", ARXIV_API_URL.format(arxiv_id=arxiv_id), label="arXiv API"
        )
        try:
            return parse_arxiv_api(xml_text)
        except ET.ParseError as exc:
            raise PaperLoadError("arXiv API returned invalid XML.") from exc


def paper_prompt_json(paper: Mapping[str, Any]) -> str:
    """Serialize the fields of a paper that the generator is allowed to see."""
    prompt_data = {
        "id": paper.get("id"),
        "title": paper.get("title"),
        "first_version_date": paper.get("first_version_date") or paper.get("date"),
        "url": paper.get("url"),
        "content": paper.get("content"),
    }
    return json.dumps(prompt_data, ensure_ascii=False, indent=2)
