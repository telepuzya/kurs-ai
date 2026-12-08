import json
import os
import sqlite3
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from .state import Run, Step

load_dotenv()

RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))
DB_FILE = "runs.sqlite3"
_lock = threading.RLock()
_conn = None


class Conflict(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _connection():
    global _conn
    if _conn is None:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(RUNS_DIR / DB_FILE, check_same_thread=False,
                               isolation_level=None, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE IF NOT EXISTS runs ("
                     "run_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, status TEXT NOT NULL, "
                     "created_at TEXT, updated_at TEXT, body TEXT NOT NULL)")
        conn.execute("CREATE INDEX IF NOT EXISTS runs_status ON runs (status, created_at)")
        _conn = conn
    return _conn


def _from_body(body):
    data = json.loads(body)
    data["steps"] = [Step(**step) for step in data.get("steps", [])]
    return Run(**data)


def save(run, expect=None):
    run.updated_at = _now()
    if run.created_at is None:
        run.created_at = run.updated_at
    body = json.dumps(asdict(run), ensure_ascii=False)
    with _lock:
        conn = _connection()
        conn.execute("BEGIN IMMEDIATE")
        try:
            if expect is not None:
                row = conn.execute("SELECT status FROM runs WHERE run_id = ?", (run.run_id,)).fetchone()
                if row is None or row[0] != expect:
                    current = row[0] if row else "немає"
                    raise Conflict(f"звернення вже в іншому статусі: {current}")
            conn.execute(
                "INSERT INTO runs (run_id, customer_id, status, created_at, updated_at, body) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(run_id) DO UPDATE SET "
                "status = excluded.status, updated_at = excluded.updated_at, body = excluded.body",
                (run.run_id, run.customer_id, run.status, run.created_at, run.updated_at, body))
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def load(run_id):
    with _lock:
        row = _connection().execute("SELECT body FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return None if row is None else _from_body(row[0])


def list_runs(status=None):
    with _lock:
        conn = _connection()
        if status is None:
            rows = conn.execute("SELECT body FROM runs ORDER BY created_at DESC, run_id DESC").fetchall()
        else:
            rows = conn.execute("SELECT body FROM runs WHERE status = ? "
                                "ORDER BY created_at DESC, run_id DESC", (status,)).fetchall()
    return [_from_body(row[0]) for row in rows]
