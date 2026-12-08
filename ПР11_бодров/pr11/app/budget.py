import datetime
import json
import logging
import os
import threading
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("app.budget")

DAILY_USD = float(os.getenv("BUDGET_DAILY_USD", "1.00"))
WARN_AT = float(os.getenv("BUDGET_WARN_AT", "0.8"))
BUDGET_FILE = os.getenv("BUDGET_FILE", "state/budget.json")
UTC_OFFSET_HOURS = float(os.getenv("BUDGET_UTC_OFFSET_HOURS", "3"))
TZ = datetime.timezone(datetime.timedelta(hours=UTC_OFFSET_HOURS))

_lock = threading.RLock()


class BudgetExceeded(Exception):
    def __init__(self, spent: float, limit: float, resets_at: str, resets_text: str, retry_after: int) -> None:
        super().__init__(f"денний ліміт витрат {limit:.2f} $ вичерпано (витрачено {spent:.4f} $); "
                         f"відновиться {resets_text}")
        self.spent = spent
        self.limit = limit
        self.resets_at = resets_at
        self.resets_text = resets_text
        self.retry_after = retry_after


def _now() -> datetime.datetime:
    return datetime.datetime.now(TZ)


def _next_midnight(now: datetime.datetime) -> datetime.datetime:
    return datetime.datetime.combine(now.date() + datetime.timedelta(days=1), datetime.time(0), tzinfo=TZ)


def _fresh(day: str) -> dict:
    return {"day": day, "spent": 0.0, "reserved": 0.0, "warned": False}


def _load() -> dict:
    today = _now().date().isoformat()
    path = Path(BUDGET_FILE)
    if BUDGET_FILE and path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if data.get("day") == today:
            return {"day": today, "spent": float(data.get("spent", 0.0)), "reserved": 0.0,
                    "warned": bool(data.get("warned"))}
    return _fresh(today)


def _save() -> None:
    if not BUDGET_FILE:
        return
    path = Path(BUDGET_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"day": _state["day"], "spent": _state["spent"], "warned": _state["warned"]}),
                   encoding="utf-8")
    os.replace(tmp, path)


_state: dict = _load()


def _roll() -> None:
    today = _now().date().isoformat()
    if _state["day"] != today:
        _state.update(_fresh(today))
        _save()


def _exceeded() -> BudgetExceeded:
    now = _now()
    resets = _next_midnight(now)
    text = f"{resets.strftime('%d.%m.%Y о %H:%M')} (UTC{UTC_OFFSET_HOURS:+g})"
    return BudgetExceeded(_state["spent"], DAILY_USD, resets.isoformat(timespec="minutes"), text,
                          int((resets - now).total_seconds()) + 1)


def settings() -> dict:
    return {"daily_usd": DAILY_USD, "warn_at": WARN_AT, "file": BUDGET_FILE,
            "utc_offset_hours": UTC_OFFSET_HOURS, "currency": "USD"}


def check(expected: float = 0.0) -> float:
    expected = max(0.0, float(expected or 0.0))
    with _lock:
        _roll()
        committed = _state["spent"] + _state["reserved"]
        if committed + expected > DAILY_USD:
            exc = _exceeded()
            log.warning("budget.exceeded", extra={"spent": round(_state["spent"], 6),
                                                  "reserved": round(_state["reserved"], 6),
                                                  "limit": DAILY_USD, "resets_at": exc.resets_at})
            raise exc
        _state["reserved"] = round(_state["reserved"] + expected, 9)
        return expected


def check_available() -> None:
    with _lock:
        _roll()
        if _state["spent"] + _state["reserved"] >= DAILY_USD:
            exc = _exceeded()
            log.warning("budget.exceeded", extra={"spent": round(_state["spent"], 6), "limit": DAILY_USD,
                                                  "resets_at": exc.resets_at, "stage": "preflight"})
            raise exc


def record(cost: float | None, reserved: float = 0.0) -> None:
    with _lock:
        _roll()
        _state["spent"] = round(_state["spent"] + (cost or 0.0), 9)
        _state["reserved"] = max(0.0, round(_state["reserved"] - reserved, 9))
        if not _state["warned"] and _state["spent"] >= WARN_AT * DAILY_USD:
            _state["warned"] = True
            log.warning("budget.warning", extra={"spent": round(_state["spent"], 6), "limit": DAILY_USD,
                                                 "share": round(_state["spent"] / DAILY_USD, 4)})
        if _state["spent"] > DAILY_USD:
            log.error("budget.overrun", extra={"spent": round(_state["spent"], 6), "limit": DAILY_USD})
        _save()


def status() -> dict:
    with _lock:
        _roll()
        spent = _state["spent"]
        reserved = _state["reserved"]
        committed = spent + reserved
        resets = _next_midnight(_now())
        return {
            "day": _state["day"],
            "spent": round(spent, 6),
            "reserved": round(reserved, 6),
            "limit": DAILY_USD,
            "remaining": round(max(0.0, DAILY_USD - committed), 6),
            "share": round(spent / DAILY_USD, 4) if DAILY_USD else None,
            "warning": committed >= WARN_AT * DAILY_USD,
            "exceeded": committed >= DAILY_USD,
            "resets_at": resets.isoformat(timespec="minutes"),
            "resets_text": f"{resets.strftime('%d.%m.%Y о %H:%M')} (UTC{UTC_OFFSET_HOURS:+g})",
            "currency": "USD",
        }
