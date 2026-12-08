import json
import logging
import math
import uuid
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import drafting, gateway, jobs, limits, samples
from .providers.base import ProviderError

log = logging.getLogger("web")

app = FastAPI(title="Помічник оператора — ПР10")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
MAX_CLIENT = 64
SYNC_STATUS = {"timeout": 504, "rate_limit": 503, "busy": 503, "unavailable": 503,
               "auth": 502, "bad_request": 502, "unknown": 500, "cancelled": 500}


class ApiError(Exception):
    def __init__(self, status: int, kind: str, message: str, retryable: bool = False,
                 headers: dict | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.kind = kind
        self.message = message
        self.retryable = retryable
        self.headers = headers


class DraftIn(BaseModel):
    request_id: str
    client: str = "anonymous"


def _body(kind: str, message: str, retryable: bool = False) -> dict:
    return {"error": {"kind": kind, "message": message, "retryable": retryable,
                      "request_id": uuid.uuid4().hex[:10]}}


@app.exception_handler(ApiError)
async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content=_body(exc.kind, exc.message, exc.retryable),
                        headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content=_body("bad_request", "некоректний запит: перевірте поля"))


@app.exception_handler(Exception)
async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
    log.exception("неочікувана помилка на %s", request.url.path)
    return JSONResponse(status_code=500, content=_body("unknown", "внутрішня помилка сервера", False))


def draft_to_dict(draft: jobs.Draft) -> dict:
    return jobs.view(draft)


def _sample(request_id: str) -> dict:
    sample = samples.get(request_id)
    if sample is None:
        raise ApiError(404, "not_found", "такого звернення немає")
    return sample


def _check_client(client: str) -> str:
    client = (client or "").strip()
    if not client or len(client) > MAX_CLIENT:
        raise ApiError(400, "bad_request", "ідентифікатор клієнта має бути від 1 до 64 символів")
    return client


def _limit(client: str) -> None:
    try:
        limits.acquire(client)
    except limits.RateLimited as exc:
        raise ApiError(429, "rate_limit",
                       f"забагато чернеток за хвилину; повторіть через {exc.retry_after} с",
                       retryable=True, headers={"Retry-After": str(exc.retry_after)})


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/health")
def api_health() -> dict:
    return {"gateway": gateway.settings(), "limits": limits.settings()}


@app.get("/api/requests")
def api_requests() -> list[dict]:
    return [samples.public(s) for s in samples.all_samples()]


@app.post("/api/drafts", status_code=202)
def api_create(payload: DraftIn) -> dict:
    sample = _sample(payload.request_id)
    client = _check_client(payload.client)
    _limit(client)
    return draft_to_dict(jobs.start(sample, client))


@app.post("/api/complete")
def api_complete(payload: DraftIn) -> dict:
    sample = _sample(payload.request_id)
    client = _check_client(payload.client)
    _limit(client)
    try:
        result = gateway.generate(drafting.build_request(sample), lambda text: None,
                                  lambda info: None, lambda: False)
    except ProviderError as err:
        headers = {"Retry-After": str(math.ceil(err.retry_after))} if err.retry_after else None
        raise ApiError(SYNC_STATUS.get(err.kind, 500), err.kind, err.message, err.retryable, headers)
    return {"text": result.text, "provider": result.provider, "model": result.model,
            "fallback": result.fallback, "attempts": result.attempts,
            "warnings": drafting.check(result.text, sample)}


@app.get("/api/drafts")
def api_drafts() -> list[dict]:
    return [draft_to_dict(d) for d in jobs.list_drafts()]


@app.get("/api/drafts/{draft_id}")
def api_draft(draft_id: str) -> dict:
    draft = jobs.get(draft_id)
    if draft is None:
        raise ApiError(404, "not_found", "такої чернетки немає")
    return draft_to_dict(draft)


@app.get("/api/drafts/{draft_id}/events")
def api_events(draft_id: str, request: Request) -> StreamingResponse:
    if jobs.get(draft_id) is None:
        raise ApiError(404, "not_found", "такої чернетки немає")
    try:
        since = int(request.headers.get("last-event-id") or 0)
    except ValueError:
        since = 0

    def stream() -> Iterator[str]:
        for event in jobs.subscribe(draft_id, since):
            if event is None:
                yield ": ping\n\n"
                continue
            data = json.dumps(event["data"], ensure_ascii=False)
            yield f"id: {event['id']}\nevent: {event['event']}\ndata: {data}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/drafts/{draft_id}/cancel")
def api_cancel(draft_id: str) -> dict:
    try:
        draft = jobs.cancel(draft_id)
    except jobs.NotFound:
        raise ApiError(404, "not_found", "такої чернетки немає")
    except jobs.Finished as exc:
        raise ApiError(409, "conflict", f"чернетка вже завершена зі статусом «{exc.status}»; скасовувати нічого")
    return draft_to_dict(draft)
