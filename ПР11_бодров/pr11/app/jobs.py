import contextvars
import copy
import datetime
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field, fields
from typing import Iterator

from . import drafting, gateway
from .providers.base import ProviderError, Result

log = logging.getLogger("app.jobs")

TERMINAL = {"done", "failed", "cancelled"}
MAX_DRAFTS = int(os.getenv("DRAFTS_KEEP", "200"))
FALLBACK_WARNING = "Чернетку склав запасний варіант, а не основна модель: перевірте її уважніше."


@dataclass
class Draft:
    draft_id: str
    request_id: str
    client: str
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: dict | None = None
    usage: dict | None = None
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)
    http_request_id: str | None = None
    fresh: bool = False
    prompt_version: str | None = None
    cost: float | None = None
    cost_estimated: bool = False
    cached: bool = False


class NotFound(Exception):
    pass


class Finished(Exception):
    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


_drafts: dict[str, Draft] = {}
_order: list[str] = []
_cancels: dict[str, threading.Event] = {}
_lock = threading.Lock()
_changed = threading.Condition(_lock)


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _publish(draft: Draft, event: str, data: dict | None = None) -> None:
    draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
    draft.updated_at = _now()
    _changed.notify_all()


def emit(draft: Draft, event: str, data: dict | None = None) -> None:
    with _changed:
        _publish(draft, event, data)


def new_draft(request_id: str, client: str, http_request_id: str | None = None, fresh: bool = False,
              prompt_version: str | None = None) -> Draft:
    draft = Draft(draft_id=uuid.uuid4().hex[:8], request_id=request_id, client=client,
                  created_at=_now(), updated_at=_now(), http_request_id=http_request_id, fresh=fresh,
                  prompt_version=prompt_version)
    with _lock:
        _drafts[draft.draft_id] = draft
        _order.insert(0, draft.draft_id)
    return draft


def get(draft_id: str) -> Draft | None:
    with _lock:
        return _drafts.get(draft_id)


def view(draft: Draft) -> dict:
    with _lock:
        data = {f.name: copy.deepcopy(getattr(draft, f.name)) for f in fields(Draft) if f.name != "events"}
        data["events"] = len(draft.events)
    return data


def list_drafts(limit: int = 50) -> list[Draft]:
    with _lock:
        return [_drafts[i] for i in _order[:limit]]


def _prune() -> None:
    if len(_order) <= MAX_DRAFTS:
        return
    for draft_id in list(_order[MAX_DRAFTS:]):
        draft = _drafts.get(draft_id)
        if draft is not None and draft.status in TERMINAL:
            _order.remove(draft_id)
            del _drafts[draft_id]
            _cancels.pop(draft_id, None)


def subscribe(draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
    while True:
        with _changed:
            draft = _drafts.get(draft_id)
            if draft is None:
                return
            pending = draft.events[since:]
            if not pending:
                if draft.status in TERMINAL:
                    return
                _changed.wait(timeout=heartbeat)
                pending = draft.events[since:]
        if not pending:
            yield None
            continue
        for event in pending:
            yield event
        since += len(pending)


def start(sample: dict, client: str, fresh: bool = False, http_request_id: str | None = None) -> Draft:
    request = drafting.build_request(sample, fresh=fresh, http_request_id=http_request_id)
    gateway.preflight(request)
    draft = new_draft(sample["id"], client, http_request_id, fresh, request.metadata["prompt_version"])
    request.metadata["draft_id"] = draft.draft_id
    cancel = threading.Event()
    with _lock:
        _cancels[draft.draft_id] = cancel
        _prune()
    log.info("draft.created", extra={"request_id": http_request_id, "draft_id": draft.draft_id,
                                     "sample": sample["id"], "client": client,
                                     "fresh": fresh, "prompt_version": draft.prompt_version})
    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(_work, draft, sample, request, cancel),
                     name=f"draft-{draft.draft_id}", daemon=True).start()
    return draft


def cancel(draft_id: str) -> Draft:
    with _changed:
        draft = _drafts.get(draft_id)
        if draft is None:
            raise NotFound(draft_id)
        if draft.status == "cancelled":
            return draft
        if draft.status in TERMINAL:
            raise Finished(draft.status)
        _cancels[draft_id].set()
    log.info("draft.cancel_requested", extra={"draft_id": draft_id})
    return draft


def _work(draft: Draft, sample: dict, request, cancel: threading.Event) -> None:
    started = time.monotonic()
    try:
        result = gateway.generate(request, lambda text: _delta(draft, text),
                                  lambda info: _status(draft, info), cancel.is_set)
    except ProviderError as err:
        _fail(draft, err, cancel, started)
    except Exception as exc:
        log.exception("збій фонової роботи чернетки %s", draft.draft_id)
        _fail(draft, ProviderError("unknown", "внутрішня помилка під час генерації",
                                   detail=type(exc).__name__), cancel, started)
    else:
        _finish(draft, sample, result, cancel, started)
    finally:
        with _changed:
            unfinished = draft.status not in TERMINAL
        if unfinished:
            _fail(draft, ProviderError("unknown", "генерацію завершено без результату"), cancel, started)


def _delta(draft: Draft, text: str) -> None:
    with _changed:
        draft.text += text
        _publish(draft, "delta", {"text": text})


def _status(draft: Draft, info: dict) -> None:
    with _changed:
        if draft.status in TERMINAL:
            return
        if "attempt" in info:
            draft.attempts = info["attempt"]
        for key in ("provider", "model"):
            if key in info:
                setattr(draft, key, info[key])
        if "fallback" in info:
            draft.fallback = bool(info["fallback"])
        if "cached" in info:
            draft.cached = bool(info["cached"])
        if "queued" in info:
            draft.status = "queued" if info["queued"] else "running"
        else:
            draft.status = "running"
        _publish(draft, "status", {"status": draft.status, **info})


def _finish(draft: Draft, sample: dict, result: Result, cancel: threading.Event, started: float) -> None:
    warnings = drafting.check(result.text, sample)
    if result.fallback:
        warnings.insert(0, FALLBACK_WARNING)
    total = round(time.monotonic() - started, 3)
    with _changed:
        if draft.status in TERMINAL:
            return
        if cancel.is_set():
            draft.status = "cancelled"
            draft.cost = result.cost
            draft.cost_estimated = result.cost_estimated
            _log_end(draft, "draft.cancelled", logging.INFO, total)
            _publish(draft, "cancelled", {})
            return
        draft.status = "done"
        draft.text = result.text
        draft.provider = result.provider
        draft.model = result.model
        draft.fallback = result.fallback
        draft.cached = result.cached
        draft.attempts = result.attempts
        draft.usage = result.usage
        draft.cost = result.cost
        draft.cost_estimated = result.cost_estimated
        draft.elapsed = {"first_token": result.first_token, "total": total}
        draft.warnings = warnings
        _log_end(draft, "draft.done", logging.INFO, total)
        _publish(draft, "done", {
            "text": draft.text, "provider": draft.provider, "model": draft.model,
            "usage": draft.usage, "elapsed": draft.elapsed, "attempts": draft.attempts,
            "fallback": draft.fallback, "cached": draft.cached, "cost": draft.cost,
            "cost_estimated": draft.cost_estimated, "warnings": draft.warnings,
        })


def _fail(draft: Draft, err: ProviderError, cancel: threading.Event, started: float) -> None:
    total = round(time.monotonic() - started, 3)
    with _changed:
        if draft.status in TERMINAL:
            return
        draft.attempts = err.attempts or draft.attempts
        draft.cost = err.cost if err.cost is not None else draft.cost
        draft.cost_estimated = err.cost_estimated or draft.cost_estimated
        if err.kind == "cancelled" or cancel.is_set():
            draft.status = "cancelled"
            _log_end(draft, "draft.cancelled", logging.INFO, total)
            _publish(draft, "cancelled", {})
            return
        draft.status = "failed"
        draft.fallback = err.fallback or draft.fallback
        draft.error = {"kind": err.kind, "message": err.message, "retryable": err.retryable,
                       "request_id": draft.http_request_id or draft.draft_id, "partial": err.partial}
        _log_end(draft, "draft.failed", logging.ERROR, total, kind=err.kind, retryable=err.retryable,
                 detail=err.detail)
        _publish(draft, "error", dict(draft.error))


def _log_end(draft: Draft, event: str, level: int, total: float, **extra) -> None:
    fields_ = {"request_id": draft.http_request_id, "draft_id": draft.draft_id, "sample": draft.request_id,
               "status": draft.status,
               "attempts": draft.attempts, "provider": draft.provider, "model": draft.model,
               "fallback": draft.fallback, "cached": draft.cached, "cost": draft.cost,
               "cost_estimated": draft.cost_estimated, "duration_ms": round(total * 1000),
               "prompt_version": draft.prompt_version,
               "first_token_ms": None if not draft.elapsed.get("first_token") else round(draft.elapsed["first_token"] * 1000)}
    fields_.update({k: v for k, v in extra.items() if v is not None})
    log.log(level, event, extra={k: v for k, v in fields_.items() if v is not None})
