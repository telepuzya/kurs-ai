import dataclasses
import logging
import os
import queue
import random
import threading
import time
from typing import Callable

from dotenv import load_dotenv

from . import budget, cache, costs
from .providers.base import Provider, ProviderError, Request, Result
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider

load_dotenv()

log = logging.getLogger("app.gateway")

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")
BASE_URL = os.getenv("LLM_BASE_URL")
API_KEY = os.getenv("LLM_API_KEY")
MODEL = os.getenv("LLM_MODEL")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))
QUEUE_WAIT = float(os.getenv("LLM_QUEUE_WAIT", "10"))

TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))

MIN_RETRY_BUDGET = 1.0
POLL = 0.1
BUSY_RETRY_AFTER = 15.0
SHARED_WAIT_NOTE = "чекає відповіді, яку вже генерує інша чернетка для того самого звернення"

_slots = threading.Semaphore(MAX_CONCURRENT)


def settings() -> dict:
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": MODEL,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "max_concurrent": MAX_CONCURRENT,
    }


def make_provider(name: str) -> Provider:
    if name == "mock":
        return MockProvider()
    if name == "openai":
        return OpenAICompatProvider("openai", BASE_URL, API_KEY, MODEL, TIMEOUT)
    if name in ("", "none"):
        raise ValueError("запасний варіант вимкнено: make_provider(\"none\") не має сенсу")
    return OpenAICompatProvider("openai", BASE_URL, API_KEY, name, TIMEOUT)


def _budget_error(exc: budget.BudgetExceeded) -> ProviderError:
    err = ProviderError("budget", f"денний ліміт витрат вичерпано; відновиться {exc.resets_text}",
                        retryable=False, retry_after=float(exc.retry_after),
                        detail=f"spent={exc.spent:.6f} limit={exc.limit:.2f}")
    return err


def preflight(request: Request) -> None:
    meta = request.metadata
    if cache.ENABLED and not meta.get("fresh"):
        key = cache.make_key(request, meta.get("prompt_version", ""), PROVIDER)
        if cache.peek(key):
            return
    try:
        budget.check_available()
    except budget.BudgetExceeded as exc:
        raise _budget_error(exc)


class _Ctx:
    def __init__(self, request: Request, on_delta, on_status, is_cancelled) -> None:
        self.request = request
        self.on_delta = on_delta
        self.on_status = on_status
        self.is_cancelled = is_cancelled
        self.started = time.monotonic()
        self.deadline = self.started + TOTAL_TIMEOUT
        self.ledger = {"cost": 0.0, "estimated": False, "attempts": 0, "queue": 0.0}


def _ids(ctx: _Ctx, provider: Provider, number: int, fallback: bool) -> dict:
    meta = ctx.request.metadata
    return {"request_id": meta.get("http_request_id"), "draft_id": meta.get("draft_id"),
            "sample": meta.get("request_id"), "attempt": number,
            "provider": provider.name, "model": provider.model,
            "prompt_version": meta.get("prompt_version"), "fallback": fallback}


def _clean(fields: dict) -> dict:
    return {k: v for k, v in fields.items() if v is not None}


def _log_cache(kind: str, key: str, ctx: _Ctx, saved_cost: float | None = None) -> None:
    meta = ctx.request.metadata
    log.info("llm.cache", extra=_clean({"cache": kind, "key": key[:12], "request_id": meta.get("http_request_id"),
                                        "draft_id": meta.get("draft_id"),
                                        "sample": meta.get("request_id"),
                                        "prompt_version": meta.get("prompt_version"),
                                        "saved_cost": saved_cost}))


def _lookup(key: str, ctx: _Ctx):
    announced = False
    while True:
        kind, value = cache.claim(key)
        if kind == "hit":
            _log_cache("hit", key, ctx, saved_cost=value.cost)
            return value, None
        if kind == "lead":
            _log_cache("miss", key, ctx)
            return None, value
        if not announced:
            announced = True
            ctx.on_status({"queued": True, "detail": SHARED_WAIT_NOTE})
        while not value.event.wait(POLL):
            if ctx.is_cancelled():
                raise ProviderError("cancelled", "генерацію скасовано")
            if time.monotonic() >= ctx.deadline:
                raise ProviderError("timeout", "очікування спільної відповіді перевищило бюджет часу")
        if value.result is not None:
            cache.note_shared()
            _log_cache("shared", key, ctx, saved_cost=value.result.cost)
            return value.result, None


def _deliver_cached(hit: Result, ctx: _Ctx) -> Result:
    result = dataclasses.replace(hit, cached=True, cost=0.0, cost_estimated=False, attempts=0,
                                 elapsed=0.0, first_token=0.0, queue_wait=0.0, fallback=False)
    ctx.on_status({"cached": True, "attempt": 0, "provider": result.provider, "model": result.model,
                   "status": "running", "detail": "відповідь із кешу"})
    ctx.on_delta(result.text)
    return result


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], is_cancelled: Callable[[], bool]) -> Result:
    ctx = _Ctx(request, on_delta, on_status, is_cancelled)
    meta = request.metadata
    fresh = bool(meta.get("fresh"))
    key = cache.make_key(request, meta.get("prompt_version", ""), PROVIDER) if cache.ENABLED else None
    flight = None
    if key is not None and fresh:
        cache.bypass()
        _log_cache("bypass", key, ctx)
    elif key is not None:
        hit, flight = _lookup(key, ctx)
        if hit is not None:
            return _deliver_cached(hit, ctx)
    try:
        result = _pipeline(ctx)
    except BaseException:
        if flight is not None:
            cache.abandon(key, flight)
        raise
    if key is not None:
        cache.store(key, result, flight)
    return result


def _pipeline(ctx: _Ctx) -> Result:
    try:
        return _run(make_provider(PROVIDER), ctx, offset=0, fallback=False)
    except ProviderError as err:
        if (err.kind in ("cancelled", "busy", "budget") or err.partial or FALLBACK == "none"
                or ctx.is_cancelled()):
            raise
        if ctx.deadline - time.monotonic() < MIN_RETRY_BUDGET:
            raise
        backup = make_provider(FALLBACK)
        meta = ctx.request.metadata
        log.warning("llm.fallback", extra=_clean({"request_id": meta.get("http_request_id"),
                                                  "draft_id": meta.get("draft_id"),
                                                  "sample": meta.get("request_id"),
                                                  "from_provider": PROVIDER, "to_provider": backup.name,
                                                  "kind": err.kind, "attempt": err.attempts}))
        ctx.on_status({"attempt": err.attempts, "provider": backup.name, "model": backup.model,
                       "fallback": True,
                       "detail": f"основний провайдер не відповів ({err.kind}); запасний варіант"})
        return _run(backup, ctx, offset=err.attempts, fallback=True)


def _finish_result(result: Result, ctx: _Ctx) -> Result:
    return dataclasses.replace(result, cost=round(ctx.ledger["cost"], 9),
                               cost_estimated=ctx.ledger["estimated"],
                               attempts=ctx.ledger["attempts"],
                               queue_wait=round(ctx.ledger["queue"], 3),
                               elapsed=round(time.monotonic() - ctx.started, 3))


def _run(provider: Provider, ctx: _Ctx, offset: int, fallback: bool) -> Result:
    attempts = 0
    while True:
        attempts += 1
        number = offset + attempts
        try:
            result, metrics = _attempt(provider, ctx, number, fallback)
        except ProviderError as err:
            counted = err.kind != "busy"
            if not counted:
                attempts -= 1
                number -= 1
            err.attempts = ctx.ledger["attempts"]
            err.fallback = fallback
            final = (err.kind in ("cancelled", "budget") or err.partial or not err.retryable
                     or (counted and attempts >= MAX_ATTEMPTS))
            pause = None
            if not final:
                pause = _pause(max(attempts, 1), err.retry_after)
                left = ctx.deadline - time.monotonic()
                if pause > left - MIN_RETRY_BUDGET:
                    if err.retry_after is not None:
                        err.message = (f"провайдер просить зачекати {err.retry_after:.0f} с — це довше за залишок "
                                       "бюджету часу; повторіть пізніше")
                    final = True
            if counted and err.kind != "budget":
                _log_attempt(logging.ERROR if final else logging.WARNING, provider, ctx, number, fallback,
                             "error", err.metrics, kind=err.kind, retryable=err.retryable)
            if final:
                raise
            ctx.on_status({"attempt": number, "provider": provider.name, "model": provider.model,
                           "fallback": fallback, "detail": f"пауза {pause:.1f} с перед спробою {number + 1}"})
            log.warning("llm.retry", extra=_clean({**_ids(ctx, provider, number, fallback),
                                                   "kind": err.kind, "pause_s": round(pause, 3)}))
            _sleep(pause, ctx.is_cancelled)
            continue
        _log_attempt(logging.INFO, provider, ctx, number, fallback, "ok", metrics)
        return _finish_result(result, ctx)


def _log_attempt(level: int, provider: Provider, ctx: _Ctx, number: int, fallback: bool, status: str,
                 metrics: dict, kind: str | None = None, retryable: bool | None = None) -> None:
    fields = {**_ids(ctx, provider, number, fallback), "status": status, "kind": kind,
              "retryable": retryable, **metrics}
    log.log(level, "llm.attempt", extra=_clean(fields))


def _pause(attempts: int, retry_after: float | None) -> float:
    if retry_after is not None:
        return retry_after
    base = min(BACKOFF_MAX, BACKOFF_BASE * 2 ** (attempts - 1))
    return base * random.uniform(0.5, 1.5)


def _sleep(seconds: float, is_cancelled) -> None:
    end = time.monotonic() + seconds
    while True:
        if is_cancelled():
            raise ProviderError("cancelled", "генерацію скасовано")
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(POLL, left))


def _acquire(ctx: _Ctx) -> None:
    limit = min(time.monotonic() + QUEUE_WAIT, ctx.deadline)
    announced = False
    while True:
        if ctx.is_cancelled():
            raise ProviderError("cancelled", "генерацію скасовано")
        if _slots.acquire(timeout=POLL):
            if announced:
                ctx.on_status({"queued": False})
            return
        if time.monotonic() >= limit:
            raise ProviderError("busy", "забагато одночасних звернень до провайдера; спробуйте за хвилину",
                                retryable=True, retry_after=BUSY_RETRY_AFTER)
        if not announced:
            announced = True
            ctx.on_status({"queued": True, "detail": "чекає вільного місця до провайдера"})


def _settle(provider: Provider, ctx: _Ctx, usage: dict | None, text: str, billed: bool,
            reserved: float) -> tuple[float, bool]:
    cost, estimated = costs.estimate(usage, provider=provider.name, model=provider.model, text=text,
                                     prompt_tokens=costs.prompt_tokens_for(ctx.request.messages),
                                     billed=billed)
    budget.record(cost, reserved)
    ctx.ledger["cost"] = round(ctx.ledger["cost"] + cost, 9)
    ctx.ledger["estimated"] = ctx.ledger["estimated"] or estimated
    return cost, estimated


def _usage_metrics(usage: dict | None) -> dict:
    if not usage:
        return {}
    return {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": usage.get("cached_tokens")}


def _attempt(provider: Provider, ctx: _Ctx, number: int, fallback: bool):
    request = ctx.request
    waited_from = time.monotonic()
    _acquire(ctx)
    queue_s = time.monotonic() - waited_from
    ctx.ledger["queue"] = round(ctx.ledger["queue"] + queue_s, 3)
    ctx.ledger["attempts"] = number
    attempt_started = time.monotonic()
    try:
        reserved = budget.check(costs.worst_case(request.messages, request.max_tokens, provider.name))
    except budget.BudgetExceeded as exc:
        _slots.release()
        raise _budget_error(exc)
    except BaseException:
        _slots.release()
        raise

    abort = threading.Event()
    events: queue.Queue = queue.Queue()

    def produce() -> None:
        source = None
        try:
            source = provider.stream(request, abort)
            for chunk in source:
                if abort.is_set():
                    break
                events.put(("chunk", chunk))
            events.put(("end", None))
        except ProviderError as exc:
            events.put(("error", exc))
        except Exception as exc:
            events.put(("error", ProviderError("unknown", "несподівана помилка провайдера",
                                               detail=f"{type(exc).__name__}: {exc}")))
        finally:
            close = getattr(source, "close", None)
            if close is not None:
                close()
            _slots.release()

    try:
        threading.Thread(target=produce, name="llm-attempt", daemon=True).start()
    except BaseException:
        _slots.release()
        budget.record(0.0, reserved)
        raise

    parts: list[str] = []
    first_at: float | None = None
    last_at: float | None = None
    usage: dict | None = None
    finish: str | None = None
    prompt_est = costs.prompt_tokens_for(request.messages)
    try:
        while True:
            now = time.monotonic()
            if ctx.is_cancelled():
                abort.set()
                raise ProviderError("cancelled", "генерацію скасовано")
            if last_at is None:
                limit = min(attempt_started + TIMEOUT, ctx.deadline)
                message = "провайдер не відповів вчасно"
            else:
                limit = min(last_at + IDLE_TIMEOUT, ctx.deadline)
                message = "провайдер замовк посеред відповіді"
            if now >= limit:
                abort.set()
                raise ProviderError("timeout", message, retryable=True,
                                    detail=f"ліміт {limit - attempt_started:.1f} с від початку спроби")
            try:
                kind, item = events.get(timeout=min(POLL, limit - now))
            except queue.Empty:
                continue
            if kind == "end":
                break
            if kind == "error":
                raise item
            moment = time.monotonic()
            if first_at is None:
                first_at = moment - attempt_started
            last_at = moment
            if item.text:
                parts.append(item.text)
                ctx.on_delta(item.text)
            if item.usage:
                usage = item.usage
            if item.finish_reason:
                finish = item.finish_reason
    except ProviderError as err:
        text = "".join(parts)
        billed = bool(parts) or usage is not None
        cost, estimated = _settle(provider, ctx, usage, text, billed, reserved)
        err.partial = err.partial or bool(parts)
        err.cost = cost
        err.cost_estimated = estimated
        err.usage = usage
        err.metrics = {"queue_ms": round(queue_s * 1000), "first_token_ms": None if first_at is None
                       else round(first_at * 1000), "duration_ms": round((time.monotonic() - attempt_started) * 1000),
                       "cost": cost, "cost_estimated": estimated, "partial": bool(parts),
                       **_usage_metrics(usage)}
        raise

    text = "".join(parts).strip()
    cost, estimated = _settle(provider, ctx, usage, text, True, reserved)
    metrics = {"queue_ms": round(queue_s * 1000), "first_token_ms": None if first_at is None
               else round(first_at * 1000), "duration_ms": round((time.monotonic() - attempt_started) * 1000),
               "cost": cost, "cost_estimated": estimated, **_usage_metrics(usage)}
    if not text:
        err = ProviderError("unknown", "провайдер повернув порожню відповідь", retryable=True)
        err.metrics = metrics
        err.cost = cost
        raise err
    result = Result(text=text, provider=provider.name, model=provider.model, usage=usage,
                    finish_reason=finish, elapsed=round(time.monotonic() - ctx.started, 3),
                    first_token=None if first_at is None else round(first_at + (attempt_started - ctx.started), 3),
                    attempts=number, fallback=fallback, cost=cost, cost_estimated=estimated,
                    queue_wait=round(queue_s, 3))
    return result, metrics
