import math
import os
import threading
import time
from collections import deque

from dotenv import load_dotenv

load_dotenv()

PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))
WINDOW = 60.0
SWEEP_AT = 1000

_lock = threading.Lock()
_hits: dict[str, deque] = {}


class RateLimited(Exception):
    def __init__(self, retry_after: int) -> None:
        super().__init__(f"ліміт вичерпано, повторіть через {retry_after} с")
        self.retry_after = retry_after


def settings() -> dict:
    return {"per_minute": PER_MINUTE}


def acquire(client: str) -> None:
    now = time.monotonic()
    with _lock:
        hits = _hits.setdefault(client, deque())
        while hits and now - hits[0] >= WINDOW:
            hits.popleft()
        if len(hits) >= PER_MINUTE:
            raise RateLimited(max(1, math.ceil(WINDOW - (now - hits[0]))))
        hits.append(now)
        if len(_hits) > SWEEP_AT:
            _sweep(now)


def _sweep(now: float) -> None:
    for client in list(_hits):
        hits = _hits[client]
        while hits and now - hits[0] >= WINDOW:
            hits.popleft()
        if not hits:
            del _hits[client]
