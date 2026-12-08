import threading
from dataclasses import dataclass, field
from typing import Iterator, Protocol

KINDS = ("timeout", "rate_limit", "unavailable", "auth", "bad_request", "busy", "budget", "cancelled", "unknown")


@dataclass
class Request:
    messages: list[dict]
    max_tokens: int
    temperature: float
    model: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    text: str
    usage: dict | None = None
    finish_reason: str | None = None


@dataclass
class Result:
    text: str
    provider: str
    model: str
    usage: dict | None = None
    finish_reason: str | None = None
    elapsed: float | None = None
    first_token: float | None = None
    attempts: int = 1
    fallback: bool = False
    cost: float | None = None
    cost_estimated: bool = False
    cached: bool = False
    queue_wait: float | None = None


class ProviderError(Exception):
    def __init__(self, kind: str, message: str, *, retryable: bool = False,
                 retry_after: float | None = None, detail: str | None = None,
                 partial: bool = False) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after
        self.detail = detail
        self.partial = partial
        self.attempts = 0
        self.fallback = False
        self.cost: float | None = None
        self.cost_estimated = False
        self.usage: dict | None = None
        self.metrics: dict = {}


class Provider(Protocol):
    name: str
    model: str

    def complete(self, request: Request, abort: threading.Event) -> Result: ...

    def stream(self, request: Request, abort: threading.Event) -> Iterator[Chunk]: ...
