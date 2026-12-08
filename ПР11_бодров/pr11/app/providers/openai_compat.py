import os
import threading
import time
from typing import Iterator

import openai
from dotenv import load_dotenv

from .base import Chunk, ProviderError, Request, Result

load_dotenv()

STREAM_USAGE = os.getenv("LLM_STREAM_USAGE", "1") == "1"
_stream_usage_ok = [STREAM_USAGE]


def _usage(obj) -> dict | None:
    if obj is None:
        return None
    prompt = getattr(obj, "prompt_tokens", None)
    completion = getattr(obj, "completion_tokens", None)
    total = getattr(obj, "total_tokens", None)
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    details = getattr(obj, "prompt_tokens_details", None)
    if details is None and isinstance(obj, dict):
        details = obj.get("prompt_tokens_details")
    cached = getattr(details, "cached_tokens", None)
    if cached is None and isinstance(details, dict):
        cached = details.get("cached_tokens")
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total,
            "cached_tokens": cached}


def _retry_after(exc) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    value = headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _scrub(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text


def translate(exc: BaseException, secret: str | None) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    detail = _scrub(f"{type(exc).__name__}: {exc}", secret)
    if isinstance(exc, openai.APITimeoutError):
        return ProviderError("timeout", "провайдер не відповів вчасно", retryable=True, detail=detail)
    if isinstance(exc, openai.RateLimitError):
        return ProviderError("rate_limit", "провайдер тимчасово обмежив запити", retryable=True,
                             retry_after=_retry_after(exc), detail=detail)
    if isinstance(exc, openai.AuthenticationError):
        return ProviderError("auth", "ключ доступу відхилено провайдером", detail=detail)
    if isinstance(exc, openai.BadRequestError):
        return ProviderError("bad_request", "провайдер не прийняв запит", detail=detail)
    if isinstance(exc, openai.InternalServerError):
        return ProviderError("unavailable", "провайдер недоступний", retryable=True, detail=detail)
    if isinstance(exc, openai.APIConnectionError):
        return ProviderError("unavailable", "немає зʼєднання з провайдером", retryable=True, detail=detail)
    if isinstance(exc, openai.APIStatusError):
        code = getattr(exc, "status_code", 0) or 0
        if code == 429:
            return ProviderError("rate_limit", "провайдер тимчасово обмежив запити", retryable=True,
                                 retry_after=_retry_after(exc), detail=detail)
        if code >= 500:
            return ProviderError("unavailable", "провайдер недоступний", retryable=True, detail=detail)
        if code in (401, 403):
            return ProviderError("auth", "ключ доступу відхилено провайдером", detail=detail)
        return ProviderError("bad_request", "провайдер не прийняв запит", detail=detail)
    return ProviderError("unknown", "несподівана помилка провайдера", detail=detail)


class OpenAICompatProvider:
    def __init__(self, name: str, base_url: str | None, api_key: str | None,
                 model: str | None, timeout: float) -> None:
        self.name = name
        self.base_url = base_url
        self.api_key = api_key
        self.model = model or ""
        self.timeout = timeout
        self._client = None
        self._lock = threading.Lock()

    def _sdk(self):
        if not self.api_key or not self.base_url:
            raise ProviderError("auth", "ключ доступу або адреса провайдера не задані в .env",
                                detail="LLM_API_KEY або LLM_BASE_URL порожній")
        with self._lock:
            if self._client is None:
                self._client = openai.OpenAI(base_url=self.base_url, api_key=self.api_key,
                                             timeout=self.timeout, max_retries=0)
            return self._client

    def _kwargs(self, request: Request) -> dict:
        return {"model": request.model or self.model, "messages": request.messages,
                "temperature": request.temperature, "max_tokens": request.max_tokens}

    def complete(self, request: Request, abort: threading.Event) -> Result:
        started = time.monotonic()
        client = self._sdk()
        try:
            response = client.chat.completions.create(**self._kwargs(request))
        except Exception as exc:
            raise translate(exc, self.api_key) from exc
        choice = response.choices[0] if response.choices else None
        text = ((choice.message.content or "") if choice is not None else "").strip()
        if not text:
            raise ProviderError("unknown", "провайдер повернув порожню відповідь", retryable=True)
        return Result(text=text, provider=self.name, model=response.model or self.model,
                      usage=_usage(response.usage),
                      finish_reason=choice.finish_reason if choice is not None else None,
                      elapsed=round(time.monotonic() - started, 3))

    def _open(self, client, kwargs: dict):
        try:
            return client.chat.completions.create(stream=True, **kwargs)
        except openai.BadRequestError as exc:
            if "stream_options" in kwargs and "stream_options" in str(exc):
                _stream_usage_ok[0] = False
                kwargs = {k: v for k, v in kwargs.items() if k != "stream_options"}
                return client.chat.completions.create(stream=True, **kwargs)
            raise

    def stream(self, request: Request, abort: threading.Event) -> Iterator[Chunk]:
        client = self._sdk()
        kwargs = self._kwargs(request)
        if _stream_usage_ok[0]:
            kwargs["stream_options"] = {"include_usage": True}
        try:
            source = self._open(client, kwargs)
        except Exception as exc:
            raise translate(exc, self.api_key) from exc
        try:
            for chunk in source:
                if abort.is_set():
                    return
                choice = chunk.choices[0] if chunk.choices else None
                delta = choice.delta.content if choice is not None and choice.delta is not None else None
                usage = _usage(getattr(chunk, "usage", None))
                finish = choice.finish_reason if choice is not None else None
                if delta or usage or finish:
                    yield Chunk(text=delta or "", usage=usage, finish_reason=finish)
        except ProviderError:
            raise
        except Exception as exc:
            raise translate(exc, self.api_key) from exc
        finally:
            close = getattr(source, "close", None)
            if close is not None:
                close()
