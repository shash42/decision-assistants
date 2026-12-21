"""Fetch, segment and select Reddit update posts (r/BestofRedditorUpdates style) for question generation.

A BoRU post reposts someone else's original post followed by their dated updates. Segmentation
splits the body into the original post, each update, and comment/verdict sections so that the
original text can be shown without the later outcome. Posts are fetched through Arctic Shift.
"""

from __future__ import annotations

import html
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Iterator
from urllib.parse import urlsplit, urlunsplit

import httpx


ARCTIC_SHIFT_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
USER_AGENT = "decision-assistants-datagen/0.1 (research use)"
POST_FIELDS = "id,title,created_utc,score,url,selftext,author,num_comments,link_flair_text,over_18"
PAGE_SIZE = 100
DEFAULT_EXCLUDED_FLAIRS = ("REPOST", "EXTERNAL")
DEFAULT_MIN_ORIGINAL_CHARS = 400
EMPTY_BODIES = ("", "[removed]", "[deleted]")

MONTHS = {name: number for number, names in enumerate((
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
    ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"),
    ("october", "oct"), ("november", "nov"), ("december", "dec")), start=1) for name in names}
MONTH_DAY_YEAR = re.compile(r"\b(?P<month>[A-Za-z]{3,9})\.?\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<year>\d{4})\b")
DAY_MONTH_YEAR = re.compile(r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<month>[A-Za-z]{3,9})\.?,?\s+(?P<year>\d{4})\b")
ISO_DATE = re.compile(r"\b(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})\b")
SLASH_DATE = re.compile(r"\b(?P<month>\d{1,2})/(?P<day>\d{1,2})/(?P<year>\d{4})\b")
ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")

ESCAPES = re.compile(r"\\([\\*_\[\]()#~>+.!-])")
LINK_HEADING = re.compile(r"^\[?\[(?P<label>[^\]]{1,200})\]\((?P<url>https?://[^)\s]+)\)\]?\s*(?P<rest>.*)$")
REDDIT_HOST = re.compile(r"^https?://(?:[a-z]+\.)?(?:reddit\.com|rareddit\.com|redd\.it|web\.archive\.org)/", re.I)
PLAIN_HEADING = re.compile(
    r"^\**\s*(?P<label>(?:(?:final|new|latest|second|third|fourth|last|small|mini|quick|big)\s+)?"
    r"update(?:\s*(?:#|no\.?\s*)?\d+)?|original post)\s*\**\s*(?:[:\-–—]\s*)?(?P<rest>.*)$", re.I)
NEW_UPDATE_MARK = re.compile(r"^#?\s*-{3,}\s*NEW UPDATE\s*-{3,}\s*$", re.I)
COMMENTS_HEADING = re.compile(
    r"^\**\s*(?:(?:relevant|top|final|concluding|notable|some|a few|selected|other|additional|more|oop'?s?)\s*)*"
    r"(?:[/&]\s*|and\s+)?(?:top\s+|relevant\s+)?comments?\s*(?:\d+|(?:from|by|with)\s+(?:the\s+)?oop'?s?)?\s*:?\s*\**\s*$", re.I)
# Editor lines that introduce comment material without the word "comments" at the end ("Additional Information in comments
# from OOP: ...", "Commenter 1: ...") also start a comments section.
COMMENTS_LEAD = re.compile(r"^\**\s*(?:commenter\s*\d+\s*:|additional\s+\[?information\]?(?:\([^)]*\))?\s+in\s+comments?\b)", re.I)
VERDICT_LINE = re.compile(r"^\**\s*(?:verdict\b|AITAH has no consensus bot|judgement\b|judgment\b)", re.I)
RECAP_HEADING = re.compile(r"^\**\s*recap\s*:?\s*\**\s*$", re.I)
EDITOR_NOTE = re.compile(r"^\(?\**\s*\(?\s*editor'?s?\s+note", re.I)
SEPARATOR = re.compile(r"^[\s*~_\-—#>]*$")
ORIGIN_SUBREDDIT = re.compile(r"originally posted (?:to|on|in)\s*\**\s*(?P<origin>r/\w+|[A-Za-z][A-Za-z ]{2,40}?)\s*(?:\**|&|,|$)", re.I)
OOP_NAME = re.compile(r"\bOOP is\s*\**\s*(?P<name>u/[\w-]+)", re.I)
TITLE_LINK_REFERENCE = re.compile(r"^(?:my|the|this|here|link|see|previous|first|original|part|read|full|source|op\b)", re.I)
TITLE_PREFIX = re.compile(r"^\s*\[[^\]]*update[^\]]*\]\s*:?\s*", re.I)
TITLE_UPDATE_PREFIX = re.compile(r"^\s*(?:final\s+|new\s+)?update\s*(?:#?\d+)?\s*[:\-–—]\s*", re.I)
TITLE_UPDATE_SUFFIX = re.compile(r"\s*(?:[+\-–—(]|\bplus\b|\bwith\b|\band\b)\s*(?:(?:a|an|the|my|his|her|their|\d+|\w+)\s+){0,4}updates?\)?\s*$", re.I)
def edit_label(purposes: str = "", purpose_tail: str = "") -> str:
    return (r"(?:(?:(?:first|second|third|fourth|final|last|small|minor|quick|mini|big)\s+)?"
            r"(?:edit(?:ed|s)?(?:\s+(?:to\s+(?:add|clarify" + purposes + r")|for\s+(?:clarity|context|formatting|spelling|grammar|typos?))" + purpose_tail + r")?"
            r"(?:\s*/\s*update)?|updates?)|eta|e\.t\.a\.?)")


EDIT_LABEL = edit_label()
# Allow "Edit to answer ..." in headings and explicit bracketed edits, while keeping bare midline matching narrow
# so sentences like "I will edit to answer any follow-up questions later" remain intact.
# The label must not consume a bracket boundary while looking for its delimiter.
BRACKETED_EDIT_LABEL = edit_label(r"|answer|mention|clear\s+up", r"(?:[ \t]+[^\s:!,;\[\]()*_]+)*")
EDIT_NUMBER = r"(?:\s*(?:#|no\.?)?\s*(?:\d+|one|two|three|four))?"
INLINE_EDIT = re.compile(r"\\?(?P<open>[\[(])\s*[*_]*\s*(?:" + EDIT_LABEL + EDIT_NUMBER + r"\s*[*_]*\s*[:!,\-–—]|" +
                         BRACKETED_EDIT_LABEL + EDIT_NUMBER + r"\s*[*_]*\s*(?:[:!,–—]|-(?=\s)))", re.I)
MIDLINE_EDIT = re.compile(r"(?:(?<=[.!?])[ \t]+|[ \t]+(?=[*_]))(?=[*_]*(?:" + EDIT_LABEL + r")" + EDIT_NUMBER + r"\s*[*_]*\s*[:!\-–—])", re.I)
# These explicit announcements also occur without a colon in real posts. A comma is accepted only inside a bracketed
# edit, since a paragraph can open "Updates, especially from my sister, ..." or "ETA, they said, ...".
EDIT_ANNOUNCEMENT = (r"edit(?:\s*#?\d+)?\s+(?:to\s+(?:add|answer|clarify|mention|clear\s+up)|because|since|people\s+were\s+asking|for\s+(?:those|people|anyone))\b|"
                     r"(?:adding|added)\s+(?:an?\s+)?edit\s+(?:because|since|to|for)\b|"
                     r"(?:ok\w*[,!.]*\s+)?(?:I\s+)?(?:finally\s+)?figured\s+out\s+how\s+to\s+edit\s+(?:this|my\s+post)\b|"
                     r"update\s*\+\s*info(?:rmation)?\b")
EDIT_MARK = re.compile(r"^[\s#*_>\[(]*(?:" + EDIT_LABEL + EDIT_NUMBER +
                       r"\s*[*_]*\s*(?:[(\[]?[\d/.\-]{5,10}[)\]]?\s*)?"
                       r"(?:[*_]*\s*[\])]?\s*(?:[:!\-–—]|$)|(?:[*_]+|[\])])\s+(?=\S))|" + EDIT_ANNOUNCEMENT + r")", re.I)
# A body that opens by announcing itself as an update ("this is an update to my post about...") is an update, not an original.
UPDATE_OPENING = re.compile(r"^\W{0,3}(?:(?:so|ok(?:ay)?|hi|hello|hey)[,!. ]+)?(?:this is|here is|here's|posting)?\s*(?:an?|my|the|another)?\s*"
                            r"(?:small|minor|quick|mini|big|final|long overdue)?\s*(?:update|follow[- ]?up)\b(?!\s*(?:my|your)\b)", re.I)


def unescape_markdown(line: str) -> str:
    return ESCAPES.sub(r"\1", line)


def clean_text(text: str) -> str:
    """Decode the HTML entities Arctic Shift returns in bodies (&amp;, &gt;, &#x200B;) and drop zero-width characters."""
    return ZERO_WIDTH.sub("", html.unescape(html.unescape(text or "")))


FINGERPRINT_STRIP = re.compile(r"[^\w\s]")


def fingerprint(text: str, chars: int = 200) -> str:
    """The opening of a text reduced to casefolded words, for matching the same original post reached through a BoRU
    compilation and directly from its subreddit (most BoRU original links are /s/ shortlinks without a post id)."""
    return " ".join(FINGERPRINT_STRIP.sub("", unescape_markdown(text or "")).casefold().split())[:chars]


def parse_heading_date(text: str) -> str | None:
    """Return the first recognizable calendar date in text as YYYY-MM-DD."""
    for pattern in (MONTH_DAY_YEAR, DAY_MONTH_YEAR, ISO_DATE, SLASH_DATE):
        for match in pattern.finditer(text):
            month = match.group("month")
            month_number = int(month) if month.isdigit() else MONTHS.get(month.lower())
            if not month_number:
                continue
            try:
                return date(int(match.group("year")), month_number, int(match.group("day"))).isoformat()
            except ValueError:
                continue
    return None


def classify_label(label: str) -> str | None:
    lowered = label.strip("* ").lower()
    if "original post" in lowered or lowered in ("original", "op", "original thread"):
        return "original"
    if re.search(r"\bupdate\b", lowered):
        return "update"
    return None


def heading_text_remainder(rest: str) -> str:
    """Text left on a heading line once its date and relative-time note are removed."""
    cleaned = rest
    for pattern in (MONTH_DAY_YEAR, DAY_MONTH_YEAR, ISO_DATE):
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"\(\s*[^()]*\)", "", cleaned)
    cleaned = re.sub(r"\bposted\b", "", cleaned, flags=re.I)
    cleaned = cleaned.strip(" *:-–—|\t")
    return cleaned if len(cleaned) > 25 else ""


def classify_heading(line: str, *, allow_title_link: bool = False) -> dict[str, Any] | None:
    """Recognize a post heading line; with allow_title_link, a leading Reddit link whose label is the
    post title (an editor style that omits the words 'Original Post') counts as the original."""
    stripped = line.strip()
    if not stripped or len(stripped) > 400:
        return None
    if NEW_UPDATE_MARK.match(stripped):
        return dict(kind="update", label="New update", url=None, date=None, remainder="")
    match = LINK_HEADING.match(stripped.replace("**", ""))
    if match:
        label, url, rest = match.group("label").strip(), match.group("url"), match.group("rest")
        kind = classify_label(label)
        if not kind and REDDIT_HOST.match(url) and len(label) > 15 and len(rest) < 80:
            # A title-only link (an editor style that omits "Original Post"/"Update"): the first is the original; a later
            # one that reads like a post title is a further post by the poster and counts as an update.
            if allow_title_link:
                kind = "original"
            elif len(label) > 25 and not TITLE_LINK_REFERENCE.match(label):
                kind = "update"
        if kind:
            return dict(kind=kind, label=label, url=url, date=parse_heading_date(rest) or parse_heading_date(label),
                        remainder=heading_text_remainder(rest))
    match = PLAIN_HEADING.match(stripped)
    if match and len(stripped) <= 300:
        rest = match.group("rest")
        return dict(kind=classify_label(match.group("label")), label=match.group("label").strip("* "), url=None,
                    date=parse_heading_date(rest), remainder=heading_text_remainder(rest))
    return None


def segment_post(selftext: str) -> dict[str, Any]:
    """Split a BoRU body into a preamble and ordered original/update/comments segments."""
    preamble: list[str] = []
    segments: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    seen_original = False
    for raw_line in clean_text(selftext).split("\n"):
        line = unescape_markdown(raw_line.rstrip())
        stripped = line.strip()
        heading = classify_heading(stripped, allow_title_link=not seen_original and not any(s["kind"] == "update" for s in segments))
        if heading and heading["kind"] == "update" and heading["url"] and not classify_label(heading["label"]) and not seen_original:
            heading = None
        if heading and heading["url"] is None and current is not None and current["kind"] in ("original", "update") \
                and not any(l.strip() for l in current["lines"]):
            # A bold "UPDATE: <title>" line directly under a dated update link is that update's title, not a new post.
            continue
        if heading:
            seen_original = seen_original or heading["kind"] == "original"
            current = dict(kind=heading["kind"], label=heading["label"], url=heading["url"],
                           date=heading["date"], lines=[])
            segments.append(current)
            if heading["remainder"]:
                current["lines"].append(heading["remainder"])
            continue
        if COMMENTS_HEADING.match(stripped) or COMMENTS_LEAD.match(stripped) or VERDICT_LINE.match(stripped) or RECAP_HEADING.match(stripped):
            kind = "recap" if RECAP_HEADING.match(stripped) else "comments"
            current = dict(kind=kind, label=stripped.strip("* :"), url=None, date=None, lines=[])
            segments.append(current)
            continue
        if current is None:
            preamble.append(stripped)
            continue
        if SEPARATOR.match(stripped) or EDITOR_NOTE.match(stripped):
            if SEPARATOR.match(stripped) and stripped == "":
                current["lines"].append("")
            continue
        current["lines"].append(line)
    for segment in segments:
        text = "\n".join(segment.pop("lines")).strip()
        segment["text"] = re.sub(r"\n{3,}", "\n\n", text)
    preamble_text = "\n".join(preamble)
    origin = ORIGIN_SUBREDDIT.search(preamble_text)
    oop = OOP_NAME.search(preamble_text)
    return dict(preamble=preamble_text, segments=segments,
                origin_subreddit=origin.group("origin").strip().removeprefix("r/") if origin else None,
                oop=oop.group("name") if oop else None)


def strip_edits(text: str) -> tuple[str, str]:
    """Remove the poster's post-hoc additions ("Edit:", "ETA:", "Update:" lines) from an original post.

    Edits are written after the post went up, sometimes after the poster acted, and can report the outcome
    (one original in the first run ended "Edit: I've finally stopped holding my husband back. He is now taking
    strict action"). Everything from the first edit marker at a line start to the end of the text is dropped; a
    marker before any body text drops its block through the next blank line after content; a bracketed inline
    "[EDIT: ...]" is cut out in place, including nested brackets. An unterminated inline edit drops the remaining tail.
    Recognizes labelled additions, not silently changed words with no edit history. Returns (kept text, dropped text)."""
    kept: list[str] = []
    dropped: list[str] = []
    pieces, cursor = [], 0
    while match := INLINE_EDIT.search(text, cursor):
        start = match.start()
        stack = ["]" if match["open"] == "[" else ")"]
        end = match.end()
        while end < len(text) and stack:
            char = text[end]
            if char in "[(":
                stack.append("]" if char == "[" else ")")
            elif char == stack[-1]:
                stack.pop()
            end += 1
        for wrapper in ("***", "**", "__", "~~", "*", "_"):
            if start - len(wrapper) >= cursor and text[start-len(wrapper):start] == wrapper and text.startswith(wrapper, end):
                start -= len(wrapper)
                end += len(wrapper)
                break
        before = text[cursor:start]
        if text[end:end+1].isspace():
            before = before.rstrip(" \t")
        pieces.append(before)
        dropped.append(text[start:end].strip())
        cursor = end
    pieces.append(text[cursor:])
    # Split once per non-heading line, so "Small update:" is not split again inside its own label.
    lines = []
    for line in "".join(pieces).split("\n"):
        lines.extend([line] if EDIT_MARK.match(unescape_markdown(line)) else MIDLINE_EDIT.sub("\n", line, count=1).split("\n"))
    index = 0
    while index < len(lines):
        line = lines[index]
        if EDIT_MARK.match(unescape_markdown(line)):
            if any(l.strip() for l in kept):
                dropped.extend(lines[index:])
                break
            # A heading-only prefix ("## Edit\n\n...") also needs its following content removed.
            heading_only = EDIT_MARK.fullmatch(unescape_markdown(line).rstrip("*_ \t])")) is not None
            while index < len(lines) and (lines[index].strip() or heading_only):
                dropped.append(lines[index])
                index += 1
                if heading_only and index < len(lines) and lines[index].strip() and not EDIT_MARK.fullmatch(unescape_markdown(lines[index])):
                    heading_only = False
            continue
        kept.append(line)
        index += 1
    return "\n".join(kept).strip(), "\n".join(dropped).strip()


def clean_title(title: str) -> str:
    cleaned = unescape_markdown(title)
    cleaned = TITLE_PREFIX.sub("", cleaned)
    cleaned = TITLE_UPDATE_PREFIX.sub("", cleaned)
    cleaned = TITLE_UPDATE_SUFFIX.sub("", cleaned)
    return cleaned.strip()


def normalize_url(url: str | None) -> str | None:
    if not url:
        return None
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


@dataclass(frozen=True)
class RedditUpdatePost:
    """One original post with its later updates, plus enough metadata to audit selection."""

    post_id: str
    title: str
    url: str
    created: str
    flair: str | None
    score: int
    origin_subreddit: str | None
    oop: str | None
    original_date: str
    original_url: str | None
    original_text: str
    updates: list[dict[str, Any]] = field(default_factory=list)
    original_edits: str = ""  # post-hoc "Edit:" text stripped from original_text, kept for audit
    pairing: str | None = None  # how separate update posts were matched to the original ("link", "author"); None for compilations

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "RedditUpdatePost":
        return cls(**{key: row[key] for key in cls.__dataclass_fields__
                      if key in row or key not in ("updates", "original_edits", "pairing")})

    def to_row(self) -> dict[str, Any]:
        return asdict(self)

    def last_update_date(self) -> str:
        return max(update["date"] for update in self.updates if update["date"])

    def dedupe_keys(self) -> tuple[str, tuple[str, str, str]]:
        """Two ways the same story can be recognised across sources: the opening of the original text, and the
        (origin subreddit, original date, title) triple for compilations whose editor trimmed the opening."""
        subreddit = (self.origin_subreddit or "").lower().removeprefix("r/")
        return fingerprint(self.original_text), (subreddit, self.original_date, fingerprint(self.title, 120))

    def story_shingles(self) -> frozenset[str]:
        return story_shingles(self.original_text)

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "id": self.post_id,
            "title": self.title,
            "origin_subreddit": self.origin_subreddit,
            "original_post": {"date": self.original_date, "text": self.original_text},
            "updates": [{"label": u["label"], "date": u["date"], "text": u["text"]} for u in self.updates],
        }


SHINGLE_WORDS = 6
SHINGLE_TOKEN = re.compile(r"[a-z]{2,}")


def story_shingles(text: str) -> frozenset[str]:
    """Word 6-grams of a text with digits, single letters and punctuation removed, so a compilation whose editor redacted
    names to initials ("Laura (44 F)" to "L (44 F)") still shares most of its shingles with the direct post."""
    words = SHINGLE_TOKEN.findall(fingerprint(text, chars=10**9))
    return frozenset(" ".join(words[i:i + SHINGLE_WORDS]) for i in range(max(0, len(words) - SHINGLE_WORDS + 1)))


class StoryIndex:
    """Recognises the same story reached through different posts: an exact dedupe key, or enough shared text
    (Jaccard similarity of word shingles at least `threshold`, or `same_author_threshold` when the same author posted
    both on the same day, which catches a story cross-posted to two subreddits)."""

    def __init__(self, threshold: float = 0.5, same_author_threshold: float = 0.2) -> None:
        self.threshold, self.same_author_threshold = threshold, same_author_threshold
        self.keys: set = set()
        self.shingles: list[frozenset[str]] = []
        self.authors: list[tuple[str | None, str]] = []
        self.postings: dict[str, list[int]] = {}

    def add(self, post: "RedditUpdatePost") -> None:
        self.keys.update(post.dedupe_keys())
        index = len(self.shingles)
        shingles = post.story_shingles()
        self.shingles.append(shingles)
        self.authors.append((post.oop, post.original_date))
        for shingle in shingles:
            self.postings.setdefault(shingle, []).append(index)

    def matches(self, post: "RedditUpdatePost") -> bool:
        if any(key in self.keys for key in post.dedupe_keys()):
            return True
        shingles = post.story_shingles()
        if not shingles:
            return False
        counts: dict[int, int] = {}
        for shingle in shingles:
            for index in self.postings.get(shingle, ()):
                counts[index] = counts.get(index, 0) + 1
        for index, shared in counts.items():
            jaccard = shared / len(shingles | self.shingles[index])
            bar = self.same_author_threshold if post.oop and self.authors[index] == (post.oop, post.original_date) else self.threshold
            if jaccard >= bar:
                return True
        return False


def select_post(raw: dict[str, Any], *, min_original_date: date,
                excluded_flairs: tuple[str, ...] = DEFAULT_EXCLUDED_FLAIRS,
                min_original_chars: int = DEFAULT_MIN_ORIGINAL_CHARS) -> tuple[RedditUpdatePost | None, str]:
    """Return (post, 'selected') or (None, rejection reason) for one raw Arctic Shift row."""
    body = (raw.get("selftext") or "").strip()
    if body in EMPTY_BODIES:
        return None, "no_body"
    flair = raw.get("link_flair_text")
    if flair in excluded_flairs:
        return None, "flair_excluded"
    parsed = segment_post(body)
    originals = [s for s in parsed["segments"] if s["kind"] == "original"]
    if not originals:
        return None, "no_original_heading"
    original = originals[0]
    if not original["date"]:
        return None, "no_original_date"
    if date.fromisoformat(original["date"]) <= min_original_date:
        return None, "original_before_cutoff"
    original_text, original_edits = strip_edits(original["text"])
    if len(original_text) < min_original_chars:
        return None, "original_too_short"
    updates = [dict(label=s["label"], date=s["date"], url=s["url"], text=s["text"])
               for s in parsed["segments"][parsed["segments"].index(original) + 1:]
               if s["kind"] == "update" and s["text"]]
    if any(not u["date"] for u in updates):
        return None, "undated_update"  # an update whose date the editor left out cannot date the effects it reports
    dated = [u for u in updates if u["date"] >= original["date"]]
    if not dated:
        return None, "no_dated_update"
    if len(dated) < len(updates):
        return None, "update_before_original"
    post = RedditUpdatePost(
        post_id=str(raw["id"]), title=clean_title(str(raw.get("title") or "")),
        url=str(raw.get("url") or f"https://www.reddit.com/comments/{raw['id']}"),
        created=datetime.fromtimestamp(int(raw["created_utc"]), UTC).date().isoformat(),
        flair=flair, score=int(raw.get("score") or 0), origin_subreddit=parsed["origin_subreddit"],
        oop=parsed["oop"], original_date=original["date"], original_url=normalize_url(original["url"]),
        original_text=original_text, updates=updates, original_edits=original_edits)
    return post, "selected"


def dedupe_posts(posts: list[RedditUpdatePost]) -> tuple[list[RedditUpdatePost], int]:
    """Keep one BoRU per original post URL: the one with the most updates, then the latest."""
    best: dict[str, RedditUpdatePost] = {}
    for post in posts:
        key = post.original_url or post.post_id
        rank = (len(post.updates), post.created)
        if key not in best or rank > (len(best[key].updates), best[key].created):
            best[key] = post
    kept = sorted(best.values(), key=lambda p: (p.created, p.post_id))
    return kept, len(posts) - len(kept)


def arctic_get(client: httpx.Client, url: str, params: dict[str, Any], attempts: int = 6) -> Any:
    """GET an Arctic Shift endpoint and return its "data"; a non-200 status or a missing data field (how the API
    signals rate limiting, and HTTP 422 "Timeout. Maybe slow down a bit" for a query it could not finish) is retried
    with growing pauses, about two minutes in all."""
    for attempt in range(attempts):
        response = client.get(url, params=params)
        if response.status_code == 200:
            data = response.json().get("data")
            if data is not None:
                return data
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Arctic Shift request failed: HTTP {response.status_code}: {response.text[:200]}")


def fetch_posts(subreddit: str, *, after: date, before: date | None = None, title: str | None = None,
                client: httpx.Client | None = None, pause: float = 0.3) -> Iterator[dict[str, Any]]:
    """Page through Arctic Shift in ascending creation order, yielding raw post rows once each; with title, only
    posts whose title contains that text."""
    own_client = client is None
    client = client or httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT})
    cursor = int(datetime.combine(after, datetime.min.time(), UTC).timestamp())
    end = int(datetime.combine(before, datetime.min.time(), UTC).timestamp()) if before else None
    seen: set[str] = set()
    try:
        while True:
            params = dict(subreddit=subreddit, limit=PAGE_SIZE, sort="asc", after=cursor, fields=POST_FIELDS)
            if end:
                params["before"] = end
            if title:
                params["title"] = title
            rows = arctic_get(client, ARCTIC_SHIFT_URL, params)
            new = [row for row in rows if row["id"] not in seen]
            for row in new:
                seen.add(row["id"])
                yield row
            if not new or len(rows) < PAGE_SIZE:
                return
            cursor = max(int(row["created_utc"]) for row in rows)
            time.sleep(pause)
    finally:
        if own_client:
            client.close()


def question_source(post: RedditUpdatePost) -> dict[str, Any]:
    """Expose title, source text and timing; keep original edits and other metadata out."""
    original, _ = strip_edits(post.original_text)
    return dict(title=post.title, original_date=post.original_date, original_text=original,
                updates=[{key: update[key] for key in ("label", "date", "text")} for update in post.updates])
