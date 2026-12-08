import logging
import os
import queue
import random
import threading
import time
from typing import Callable

from dotenv import load_dotenv

from .providers.base import Provider, ProviderError, Request, Result
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider

load_dotenv()

log = logging.getLogger("gateway")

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


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], is_cancelled: Callable[[], bool]) -> Result:
    started = time.monotonic()
    deadline = started + TOTAL_TIMEOUT
    primary = make_provider(PROVIDER)
    try:
        return _run(primary, request, on_delta, on_status, is_cancelled, started, deadline,
                    fallback=False, offset=0)
    except ProviderError as err:
        if err.kind in ("cancelled", "busy") or err.partial or FALLBACK == "none" or is_cancelled():
            raise
        if deadline - time.monotonic() < MIN_RETRY_BUDGET:
            raise
        backup = make_provider(FALLBACK)
        log.warning("основний провайдер не відповів (%s), запасний варіант %s", err.kind, backup.name)
        on_status({"attempt": err.attempts, "provider": backup.name, "model": backup.model,
                   "fallback": True,
                   "detail": f"основний провайдер не відповів ({err.kind}); запасний варіант"})
        return _run(backup, request, on_delta, on_status, is_cancelled, started, deadline,
                    fallback=True, offset=err.attempts)


def _run(provider: Provider, request: Request, on_delta, on_status, is_cancelled,
         started: float, deadline: float, fallback: bool, offset: int) -> Result:
    attempts = 0
    while True:
        attempts += 1
        number = offset + attempts
        try:
            return _attempt(provider, request, on_delta, on_status, is_cancelled,
                            started, deadline, number, fallback)
        except ProviderError as err:
            if err.kind == "busy":
                attempts -= 1
                number -= 1
            err.attempts = number
            err.fallback = fallback
            if err.kind == "cancelled" or err.partial or not err.retryable or attempts >= MAX_ATTEMPTS:
                raise
            pause = _pause(attempts, err.retry_after)
            left = deadline - time.monotonic()
            if pause > left - MIN_RETRY_BUDGET:
                if err.retry_after is not None:
                    err.message = (f"провайдер просить зачекати {err.retry_after:.0f} с — це довше за залишок "
                                   "бюджету часу; повторіть пізніше")
                raise
            on_status({"attempt": number, "provider": provider.name, "model": provider.model,
                       "fallback": fallback,
                       "detail": f"пауза {pause:.1f} с перед спробою {number + 1}"})
            _sleep(pause, is_cancelled)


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


def _acquire(on_status, is_cancelled, deadline: float) -> None:
    limit = min(time.monotonic() + QUEUE_WAIT, deadline)
    announced = False
    while True:
        if is_cancelled():
            raise ProviderError("cancelled", "генерацію скасовано")
        if _slots.acquire(timeout=POLL):
            if announced:
                on_status({"queued": False})
            return
        if time.monotonic() >= limit:
            raise ProviderError("busy", "забагато одночасних звернень до провайдера; спробуйте за хвилину",
                                retryable=True, retry_after=BUSY_RETRY_AFTER)
        if not announced:
            announced = True
            on_status({"queued": True, "detail": "чекає вільного місця до провайдера"})


def _attempt(provider: Provider, request: Request, on_delta, on_status, is_cancelled,
             started: float, deadline: float, number: int, fallback: bool) -> Result:
    _acquire(on_status, is_cancelled, deadline)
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
        raise

    parts: list[str] = []
    first_at: float | None = None
    last_at: float | None = None
    usage = None
    finish = None
    attempt_started = time.monotonic()
    on_status({"attempt": number, "provider": provider.name, "model": provider.model,
               "fallback": fallback, "status": "running", "detail": f"спроба {number}"})
    try:
        while True:
            now = time.monotonic()
            if is_cancelled():
                abort.set()
                raise ProviderError("cancelled", "генерацію скасовано")
            if last_at is None:
                limit = min(attempt_started + TIMEOUT, deadline)
                message = "провайдер не відповів вчасно"
            else:
                limit = min(last_at + IDLE_TIMEOUT, deadline)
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
                first_at = moment - started
            last_at = moment
            if item.text:
                parts.append(item.text)
                on_delta(item.text)
            if item.usage:
                usage = item.usage
            if item.finish_reason:
                finish = item.finish_reason
    except ProviderError as err:
        err.partial = err.partial or bool(parts)
        raise

    text = "".join(parts).strip()
    if not text:
        raise ProviderError("unknown", "провайдер повернув порожню відповідь", retryable=True)
    return Result(text=text, provider=provider.name, model=provider.model, usage=usage,
                  finish_reason=finish, elapsed=round(time.monotonic() - started, 3),
                  first_token=None if first_at is None else round(first_at, 3),
                  attempts=number, fallback=fallback)
