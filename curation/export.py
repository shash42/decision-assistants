"""Export selected, audited questions in the public Parquet format."""
import argparse
from datetime import date
import json
from pathlib import Path
from evaluation.cases import freeze_case
from urllib.parse import urlsplit, urlunsplit

import pyarrow as pa
import pyarrow.parquet as pq

DOMAINS = ("science", "reddit", "news")
SCHEMA = pa.schema([
    (key, pa.string()) for key in ("sample_id", "source_id", "forecast_date", "source_publication_date",
                                   "source_url", "background", "question", "reference_answer")
] + [("mcqs", pa.list_(pa.struct([
    ("mcq_id", pa.string()), ("question", pa.string()), ("options", pa.list_(pa.string())),
    ("correct_option_text", pa.string()), ("resolution_date", pa.string()),
])))])


def rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def date_or_null(value):
    if not value:
        return None
    return date.fromisoformat(value[:10]).isoformat()


def public_url(value, domain):
    if not value:
        return None
    url = urlsplit(value)
    if url.scheme not in ("https", "http") or not url.hostname or url.username or url.password:
        return None
    if domain == "reddit" and url.hostname not in ("reddit.com", "www.reddit.com", "old.reddit.com", "redd.it"):
        return None
    return urlunsplit((url.scheme, url.netloc, url.path, "", ""))


def sources(domain, path):
    if domain == "reddit":
        return {r["source_id"]: (r["post"]["original_date"], r["post"].get("original_url"))
                for r in rows(path)}
    if domain == "science":
        from .domains_config import science_paper

        return {r["source_id"]: (paper.get("first_version_date") or paper.get("date"), paper.get("url"))
                for r in rows(path) for paper in [science_paper(r)]}
    data = (r["article"] for r in rows(path))
    return {r["id"]: (r.get("first_version_date") or r.get("date_publish") or r["date"], r.get("url"))
            for r in data}


def pack(domain, folder, source_file):
    catalogue = sources(domain, source_file)
    audits = {a["sample_id"]: a for a in rows(folder / "audited.jsonl")}
    for q in rows(folder / "questions.jsonl"):
        sid = q["sample_id"]
        audit = audits.get(sid)
        if not audit or not audit["dimensions"]:
            continue
        pub, url = catalogue[q["source_id"]]
        frozen = freeze_case({"sample_id": sid, "dimensions": audit["dimensions"]}, seed=0)
        mcqs = [dict(mcq_id=f"{sid}:{i}", question=d["claim"], options=d["levels"],
                     correct_option_text=d["truth"], resolution_date=date_or_null(d.get("resolution_date")))
                for i, d in enumerate(frozen["dimensions"])]
        answer = audit.get("updated_reference_answer") or q["answer"]
        if not (q["background"].strip() and q["question"].strip() and answer.strip()):
            raise ValueError(f"Incomplete question: {sid}")
        yield dict(sample_id=sid, source_id=q["source_id"], forecast_date=q["date"],
                   source_publication_date=date_or_null(pub), source_url=public_url(url, domain),
                   background=q["background"], question=q["question"], reference_answer=answer, mcqs=mcqs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sources", type=Path)
    args = parser.parse_args()
    records = list(pack(args.domain, args.folder, args.sources or args.folder / "sources.jsonl"))
    if not records or len({r["sample_id"] for r in records}) != len(records):
        raise ValueError("Expected distinct questions with verified MCQs")
    pq.write_table(pa.Table.from_pylist(records, schema=SCHEMA), args.output,
                   compression="zstd", row_group_size=256, write_page_index=True)
