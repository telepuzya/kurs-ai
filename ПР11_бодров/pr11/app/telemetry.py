import contextvars
import datetime
import json
import logging
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

LOG_FILE = Path(os.getenv("LOG_FILE", "logs/app.jsonl"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
API_KEY = os.getenv("LLM_API_KEY") or ""

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)

BLOCKED = frozenset({"text", "facts", "messages", "prompt", "customer", "reply", "reply_example",
                     "delta", "api_key", "client_text", "exc_text"})
_STANDARD = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def settings() -> dict:
    return {"log_file": LOG_FILE.as_posix(), "log_level": LOG_LEVEL}


def _extra(record: logging.LogRecord) -> dict:
    return {k: v for k, v in record.__dict__.items() if k not in _STANDARD and not k.startswith("_")}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        extra = _extra(record)
        request_id = extra.pop("request_id", None) or request_id_var.get()
        if request_id:
            data["request_id"] = request_id
        for key, value in extra.items():
            if key not in BLOCKED:
                data[key] = value
        if record.exc_info:
            data["exc"] = self.formatException(record.exc_info)
        line = json.dumps(data, ensure_ascii=False, default=str)
        if API_KEY and API_KEY in line:
            line = line.replace(API_KEY, "***")
        return line


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        fields = " ".join(f"{k}={v}" for k, v in _extra(record).items())
        line = f"{stamp} {record.levelname:<7} {record.getMessage()}  {fields}".rstrip()
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup() -> None:
    root = logging.getLogger()
    if getattr(root, "_pr11_configured", False):
        return
    setattr(root, "_pr11_configured", True)
    root.setLevel(LOG_LEVEL)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    root.addHandler(file_handler)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(ConsoleFormatter())
    root.addHandler(console)
    logging.getLogger("uvicorn.access").disabled = True
