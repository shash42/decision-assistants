"""Append request-level usage alongside evaluation artifacts."""

from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
from math import isfinite
from threading import Lock


_scope = ContextVar("eval_usage_scope", default=None)
_request = ContextVar("eval_usage_request", default=None)
_write_lock = Lock()


def usage_path(output):
    name = "api_usage" if output.stem == "scores" else f"{output.stem}_api_usage"
    return output.with_name(f"{name}.jsonl")


@asynccontextmanager
async def usage_case(journal, case, *, evaluator):
    token = _scope.set((journal, case, evaluator))
    try:
        yield
    finally:
        _scope.reset(token)


@contextmanager
def usage_request(*, backend, role, options):
    token = _request.set((backend, role, options))
    try:
        yield
    finally:
        _request.reset(token)


def _counters(data):
    counters = {}
    for key, value in data.items():
        if type(value) is int or (type(value) is float and isfinite(value)):
            counters[key] = value
        elif isinstance(value, dict) and (details := _counters(value)):
            counters[key] = details
    return counters


def record_usage(response, *, backend, role, options):
    _record(response.response_json, getattr(response, "usage", None) or {}, backend, role, options)


def record_rejected_usage(raw, usage=None):
    if request := _request.get():
        _record(raw, usage or {}, *request, rejected=True)


def _record(raw, client_usage, backend, role, options, *, rejected=False):
    scope = _scope.get()
    if scope is None or scope[0] is None:
        return
    journal, case, evaluator = scope
    provider_usage = raw.get("usage") or {}
    reported = _counters(provider_usage)
    counters = {**reported, **_counters(client_usage)}
    choices = raw.get("choices") or []
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sample_id": case.get("sample_id"), "domain": case.get("domain"), "evaluator": evaluator,
        "role": role, "backend": backend, "model": options["model"],
        "finish_reason": choices[0].get("finish_reason") if choices else raw.get("stop_reason"),
        "usage": counters,
    }
    if rejected:
        record["rejected"] = True
    for field in ("reasoning_effort", "max_tokens", "model_path"):
        if field in options:
            record[field] = options[field]
    for field in ("provider", "service_tier"):
        if isinstance(raw.get(field), str):
            record[field] = raw[field]
    for raw_field, name in (("id", "response_id"), ("model", "served_model"), ("request_id", "request_id")):
        if isinstance(raw.get(raw_field), str):
            record[name] = raw[raw_field]
    for source in (reported, _counters({key: raw.get(key) for key in ("cost", "cost_usd")}), counters):
        cost = source.get("cost_usd", source.get("cost"))
        if cost is not None:
            record["cost_usd"] = cost
            record["cost_source"] = (
                client_usage["cost_source"] if source is counters and "cost_source" in client_usage
                else "provider_reported"
            )
            break
    with _write_lock:
        journal.write(json.dumps(record) + "\n")
