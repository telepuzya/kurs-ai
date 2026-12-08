import json
import logging
import math
import re
import time
import uuid
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import budget, cache, costs, drafting, gateway, jobs, limits, samples, telemetry
from .providers.base import ProviderError

telemetry.setup()

log = logging.getLogger("app.web")

app = FastAPI(title="Помічник оператора — ПР11")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
MAX_CLIENT = 64
RID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
SYNC_STATUS = {"timeout": 504, "rate_limit": 503, "busy": 503, "unavailable": 503,
               "auth": 502, "bad_request": 502, "unknown": 500, "cancelled": 500, "budget": 429}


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
    fresh: bool = False


def _rid() -> str:
    return telemetry.request_id_var.get() or telemetry.new_request_id()


def _body(kind: str, message: str, retryable: bool = False) -> dict:
    return {"error": {"kind": kind, "message": message, "retryable": retryable, "request_id": _rid()}}


def _error_for(err: ProviderError) -> ApiError:
    if err.kind == "budget":
        return ApiError(429, "budget", err.message, False, {"Retry-After": str(int(err.retry_after or 60))})
    status = SYNC_STATUS.get(err.kind, 500)
    headers = None
    if err.retry_after and status in (429, 503):
        headers = {"Retry-After": str(max(1, math.ceil(err.retry_after)))}
    return ApiError(status, err.kind, err.message, err.retryable, headers)


@app.middleware("http")
async def request_context(request: Request, call_next):
    incoming = request.headers.get("x-request-id", "")
    rid = incoming if RID_PATTERN.fullmatch(incoming) else telemetry.new_request_id()
    token = telemetry.request_id_var.set(rid)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        telemetry.request_id_var.reset(token)
    response.headers["X-Request-ID"] = rid
    if request.method != "GET" or response.status_code >= 400:
        log.info("http.request", extra={"request_id": rid, "method": request.method,
                                        "path": request.url.path, "status_code": response.status_code,
                                        "duration_ms": round((time.perf_counter() - started) * 1000)})
    return response


@app.exception_handler(ApiError)
async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content=_body(exc.kind, exc.message, exc.retryable),
                        headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content=_body("bad_request", "некоректний запит: перевірте поля"))


@app.exception_handler(Exception)
async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
    rid = _rid()
    log.exception("неочікувана помилка на %s", request.url.path, extra={"request_id": rid})
    return JSONResponse(status_code=500, content=_body("unknown", "внутрішня помилка сервера"))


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
    return {"gateway": gateway.settings(), "limits": limits.settings(), "cache": cache.settings(),
            "budget": budget.settings(), "prices": costs.settings(),
            "prompt_version": drafting.PROMPT_VERSION_FULL,
            "log_file": telemetry.settings()["log_file"]}


@app.get("/api/usage")
def api_usage() -> dict:
    return {"budget": budget.status(), "cache": cache.stats()}


@app.get("/api/requests")
def api_requests() -> list[dict]:
    return [samples.public(s) for s in samples.all_samples()]


@app.post("/api/drafts", status_code=202)
def api_create(payload: DraftIn) -> dict:
    sample = _sample(payload.request_id)
    client = _check_client(payload.client)
    _limit(client)
    try:
        draft = jobs.start(sample, client, fresh=payload.fresh, http_request_id=_rid())
    except ProviderError as err:
        raise _error_for(err)
    return draft_to_dict(draft)


@app.post("/api/complete")
def api_complete(payload: DraftIn) -> dict:
    sample = _sample(payload.request_id)
    client = _check_client(payload.client)
    _limit(client)
    request = drafting.build_request(sample, fresh=payload.fresh, http_request_id=_rid())
    try:
        gateway.preflight(request)
        result = gateway.generate(request, lambda text: None, lambda info: None, lambda: False)
    except ProviderError as err:
        raise _error_for(err)
    return {"text": result.text, "provider": result.provider, "model": result.model,
            "fallback": result.fallback, "cached": result.cached, "attempts": result.attempts,
            "cost": result.cost, "cost_estimated": result.cost_estimated,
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
