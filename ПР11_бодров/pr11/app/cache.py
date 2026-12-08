import dataclasses
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

from dotenv import load_dotenv

from .providers.base import Request, Result

load_dotenv()

ENABLED = os.getenv("CACHE_ENABLED", "1") == "1"
TTL_SECONDS = float(os.getenv("CACHE_TTL_SECONDS", "3600"))
MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "500"))
CACHE_FILE = os.getenv("CACHE_FILE", "state/cache.json")

_RESULT_FIELDS = {f.name for f in dataclasses.fields(Result)}
_lock = threading.RLock()
_entries: OrderedDict = OrderedDict()
_flights: dict = {}
_counts = {"hits": 0, "misses": 0, "bypassed": 0, "shared": 0, "stored": 0, "evicted": 0}


class Flight:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Result | None = None


def settings() -> dict:
    return {"enabled": ENABLED, "ttl_seconds": TTL_SECONDS, "max_entries": MAX_ENTRIES,
            "file": CACHE_FILE or None}


def make_key(request: Request, prompt_version: str, provider: str) -> str:
    payload = {
        "provider": provider,
        "model": request.model or "",
        "prompt_version": prompt_version,
        "messages": request.messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cacheable(result: Result) -> bool:
    return (not result.fallback and not result.cached and bool(result.text)
            and result.finish_reason in (None, "stop"))


def _restore(data: dict) -> Result:
    return Result(**{k: v for k, v in data.items() if k in _RESULT_FIELDS})


def _save_locked() -> None:
    if not CACHE_FILE:
        return
    now = time.time()
    data = {k: v for k, v in _entries.items() if v["expires"] > now}
    path = Path(CACHE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_file() -> None:
    if not CACHE_FILE or not Path(CACHE_FILE).exists():
        return
    try:
        data = json.loads(Path(CACHE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    now = time.time()
    for key, entry in data.items():
        if entry.get("expires", 0) > now:
            _entries[key] = entry
    while len(_entries) > MAX_ENTRIES:
        _entries.popitem(last=False)


_load_file()


def claim(key: str):
    now = time.time()
    with _lock:
        entry = _entries.get(key)
        if entry is not None:
            if entry["expires"] > now:
                _entries.move_to_end(key)
                _counts["hits"] += 1
                return "hit", _restore(entry["result"])
            del _entries[key]
        flight = _flights.get(key)
        if flight is not None:
            return "wait", flight
        flight = Flight()
        _flights[key] = flight
        _counts["misses"] += 1
        return "lead", flight


def peek(key: str) -> bool:
    with _lock:
        entry = _entries.get(key)
        return entry is not None and entry["expires"] > time.time()


def bypass() -> None:
    with _lock:
        _counts["bypassed"] += 1


def note_shared() -> None:
    with _lock:
        _counts["shared"] += 1


def store(key: str, result: Result, flight: Flight | None) -> None:
    with _lock:
        if flight is not None and _flights.get(key) is flight:
            del _flights[key]
        if _cacheable(result):
            _entries[key] = {"expires": time.time() + TTL_SECONDS,
                             "result": dataclasses.asdict(dataclasses.replace(result, cached=False))}
            _entries.move_to_end(key)
            _counts["stored"] += 1
            while len(_entries) > MAX_ENTRIES:
                _entries.popitem(last=False)
                _counts["evicted"] += 1
            _save_locked()
        if flight is not None:
            flight.result = result
            flight.event.set()


def abandon(key: str, flight: Flight) -> None:
    with _lock:
        if _flights.get(key) is flight:
            del _flights[key]
        flight.result = None
        flight.event.set()


def stats() -> dict:
    with _lock:
        hits, misses = _counts["hits"], _counts["misses"]
        total = hits + misses
        return {
            "enabled": ENABLED,
            "hits": hits,
            "misses": misses,
            "bypassed": _counts["bypassed"],
            "shared": _counts["shared"],
            "stored": _counts["stored"],
            "evicted": _counts["evicted"],
            "entries": len(_entries),
            "hit_rate": round(hits / total, 4) if total else None,
        }
