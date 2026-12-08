import os
import random
import re
import threading
from typing import Iterator

from dotenv import load_dotenv

from .. import samples
from .base import Chunk, ProviderError, Request, Result

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "600"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "40"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")
FAILURE_PLAN = [p.strip() for p in os.getenv("MOCK_FAILURE_PLAN", "").split(",") if p.strip()]
MID_STREAM_AFTER = int(os.getenv("MOCK_MID_STREAM_AFTER", "5"))
RETRY_AFTER = float(os.getenv("MOCK_RETRY_AFTER", "2"))
STALL_S = float(os.getenv("MOCK_STALL_MS", "60000")) / 1000
WORDS_PER_CHUNK = 3
FALLBACK_REPLY = ("Добрий день! Ваше звернення отримано, ми відповімо найближчим часом. "
                  "З повагою, служба підтримки «Сузірʼя».")

_calls = 0
_calls_lock = threading.Lock()


def _next_outcome() -> str:
    global _calls
    with _calls_lock:
        _calls += 1
        number = _calls
    if FAILURE_PLAN:
        return FAILURE_PLAN[(number - 1) % len(FAILURE_PLAN)]
    if FAILURE_RATE > 0 and random.random() < FAILURE_RATE:
        return FAILURE_KIND
    return "ok"


def _failure(kind: str, partial: bool = False) -> ProviderError:
    table = {
        "timeout": ("timeout", "підставний провайдер не відповів вчасно", True),
        "rate_limit": ("rate_limit", "підставний провайдер тимчасово обмежив запити", True),
        "unavailable": ("unavailable", "підставний провайдер недоступний", True),
        "mid_stream": ("unavailable", "відповідь перервано посеред тексту", True),
        "auth": ("auth", "підставний провайдер відхилив ключ", False),
        "bad_request": ("bad_request", "підставний провайдер не прийняв запит", False),
    }
    code, message, retryable = table.get(kind, ("unknown", "підставний провайдер: невідома помилка", False))
    return ProviderError(code, message, retryable=retryable,
                         retry_after=RETRY_AFTER if kind == "rate_limit" else None,
                         detail=f"mock:{kind}", partial=partial)


def _reply(request: Request) -> str:
    sample = samples.get(str(request.metadata.get("request_id", "")))
    if sample and sample.get("reply_example"):
        return sample["reply_example"]
    return FALLBACK_REPLY


def _pieces(text: str) -> list[str]:
    words = re.findall(r"\S+\s*", text)
    return ["".join(words[i:i + WORDS_PER_CHUNK]) for i in range(0, len(words), WORDS_PER_CHUNK)]


def _usage(request: Request, text: str) -> dict:
    prompt = sum(len(str(m.get("content", ""))) for m in request.messages) // 3
    completion = len(text) // 3
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


class MockProvider:
    name = "mock"
    model = "mock-1"

    def complete(self, request: Request, abort: threading.Event) -> Result:
        outcome = _next_outcome()
        if outcome == "stall":
            abort.wait(STALL_S)
            raise _failure("timeout")
        if outcome != "ok":
            raise _failure(outcome)
        if abort.wait(FIRST_DELAY_MS / 1000):
            raise ProviderError("cancelled", "генерацію скасовано")
        text = _reply(request)
        return Result(text=text, provider=self.name, model=self.model, usage=_usage(request, text),
                      finish_reason="stop")

    def stream(self, request: Request, abort: threading.Event) -> Iterator[Chunk]:
        outcome = _next_outcome()
        if outcome == "stall":
            abort.wait(STALL_S)
            raise _failure("timeout")
        if outcome not in ("ok", "mid_stream"):
            raise _failure(outcome)
        if abort.wait(FIRST_DELAY_MS / 1000):
            return
        text = _reply(request)
        for index, piece in enumerate(_pieces(text)):
            if outcome == "mid_stream" and index == MID_STREAM_AFTER:
                raise _failure("mid_stream", partial=True)
            if abort.is_set():
                return
            yield Chunk(text=piece)
            if abort.wait(DELAY_MS / 1000):
                return
        yield Chunk(text="", usage=_usage(request, text), finish_reason="stop")
