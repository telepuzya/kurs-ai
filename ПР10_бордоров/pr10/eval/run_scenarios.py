import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

os.environ.update({"LLM_PROVIDER": "mock", "LLM_FALLBACK": "none", "LLM_TIMEOUT": "2",
                   "LLM_IDLE_TIMEOUT": "1", "LLM_TOTAL_TIMEOUT": "12", "LLM_MAX_ATTEMPTS": "3",
                   "LLM_BACKOFF_BASE": "0.2", "LLM_BACKOFF_MAX": "1", "LLM_MAX_CONCURRENT": "2",
                   "LLM_QUEUE_WAIT": "5", "RATE_LIMIT_PER_MINUTE": "10"})

from app import gateway, jobs, limits, samples
from app.providers import mock

SAMPLE = samples.get("d01")
RESULTS: list[dict] = []

def reset(**extra) -> None:
    gateway.PROVIDER = "mock"
    gateway.FALLBACK = "none"
    gateway.API_KEY = None
    gateway.BASE_URL = None
    gateway.TIMEOUT = 2.0
    gateway.IDLE_TIMEOUT = 1.0
    gateway.TOTAL_TIMEOUT = 12.0
    gateway.MAX_ATTEMPTS = 3
    gateway.BACKOFF_BASE = 0.2
    gateway.BACKOFF_MAX = 1.0
    gateway.QUEUE_WAIT = 5.0
    mock.FIRST_DELAY_MS = 300
    mock.DELAY_MS = 30
    mock.FAILURE_PLAN = []
    mock.FAILURE_RATE = 0.0
    mock.RETRY_AFTER = 0.5
    mock.MID_STREAM_AFTER = 3
    mock._calls = 0
    for key, value in extra.items():
        setattr(gateway if hasattr(gateway, key) else mock, key, value)

def run_draft(sample=SAMPLE, on_first_delta=None) -> tuple[jobs.Draft, list[dict], float, float | None]:
    started = time.monotonic()
    draft = jobs.start(sample, "eval")
    events, first = [], None
    for event in jobs.subscribe(draft.draft_id, 0, heartbeat=1.0):
        if event is None:
            continue
        events.append(event)
        if event["event"] == "delta":
            if first is None:
                first = time.monotonic() - started
                if on_first_delta:
                    on_first_delta(draft)
    return jobs.get(draft.draft_id), events, time.monotonic() - started, first

def summarize(draft, events, total, first) -> dict:
    statuses = [(e["data"].get("attempt"), e["data"].get("detail")) for e in events if e["event"] == "status"]
    return {
        "status": draft.status, "attempts": draft.attempts, "provider": draft.provider,
        "fallback": draft.fallback, "error": draft.error, "text_len": len(draft.text),
        "first_fragment": None if first is None else round(first, 2), "total": round(total, 2),
        "events": [e["event"] for e in events if e["event"] != "delta"],
        "status_trace": statuses, "warnings": draft.warnings,
        "running_left": draft.status not in jobs.TERMINAL,
    }

def scenario(name: str, expect: str):
    def wrap(fn):
        def run():
            reset()
            try:
                out = fn()
                ok = bool(out.pop("_ok", True))
            except Exception as exc:
                out, ok = {"exception": f"{type(exc).__name__}: {exc}"}, False
            RESULTS.append({"scenario": name, "expect": expect, "pass": ok, **out})
            print(("PASS" if ok else "FAIL"), name, {k: out[k] for k in ("status", "attempts") if k in out})
        RUNNERS.append(run)
        return fn
    return wrap

RUNNERS: list = []

@scenario("1 звичайна чернетка", "done, 1 спроба, перший фрагмент швидко")
def s1():
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = d.status == "done" and d.attempts == 1 and f is not None and f < 1.5 and not d.warnings
    return out

@scenario("2 таймаут спроби, повтор рятує", "done після 2 спроб")
def s2():
    mock.FAILURE_PLAN[:] = ["stall", "ok"]
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = d.status == "done" and d.attempts == 2
    return out

@scenario("3 таймаут бездіяльності посеред потоку", "failed, partial, 1 спроба, текст лишився")
def s3():
    mock.DELAY_MS = 2500
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = (d.status == "failed" and d.error and d.error["kind"] == "timeout"
                  and d.error["partial"] and d.attempts == 1 and d.text)
    return out

@scenario("4 тимчасовий збій, повтор рятує", "done після 2 спроб")
def s4():
    mock.FAILURE_PLAN[:] = ["unavailable", "ok"]
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = d.status == "done" and d.attempts == 2
    return out

@scenario("5 збій назавжди", "failed, рівно MAX_ATTEMPTS спроб, retryable")
def s5():
    mock.FAILURE_PLAN[:] = ["unavailable"]
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = (d.status == "failed" and d.attempts == 3 and d.error["retryable"]
                  and d.error["kind"] == "unavailable")
    return out

@scenario("6 запасний варіант після відмови ключа", "done, fallback=True, позначено")
def s6():
    gateway.PROVIDER = "openai"
    gateway.FALLBACK = "mock"
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = (d.status == "done" and d.fallback and d.provider == "mock"
                  and any("запасний" in w for w in d.warnings))
    return out

@scenario("7 збій доступу не повторюють", "failed, 1 спроба, retryable=False")
def s7():
    mock.FAILURE_PLAN[:] = ["auth"]
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = d.status == "failed" and d.attempts == 1 and d.error["kind"] == "auth" and not d.error["retryable"]
    return out

@scenario("8 429 з Retry-After вміщується в бюджет", "done після 2 спроб, пауза ≥ Retry-After")
def s8():
    mock.FAILURE_PLAN[:] = ["rate_limit", "ok"]
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = d.status == "done" and d.attempts == 2 and t >= 0.5
    return out

@scenario("9 Retry-After більший за бюджет — не чекаємо", "failed одразу, повідомлення про бюджет")
def s9():
    mock.FAILURE_PLAN[:] = ["rate_limit", "ok"]
    mock.RETRY_AFTER = 30
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = d.status == "failed" and d.attempts == 1 and "бюджет" in d.error["message"]
    return out

@scenario("10 обрив посеред потоку — без повтору з нуля", "failed, partial, текст видно")
def s10():
    mock.FAILURE_PLAN[:] = ["mid_stream", "ok"]
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = d.status == "failed" and d.attempts == 1 and d.error["partial"] and d.text
    return out

@scenario("11 бюджет часу на весь запит", "failed після першої спроби, не більше TOTAL")
def s11():
    gateway.TOTAL_TIMEOUT = 2.5
    mock.FAILURE_PLAN[:] = ["stall", "ok", "ok"]
    d, ev, t, f = run_draft()
    out = summarize(d, ev, t, f)
    out["_ok"] = d.status == "failed" and d.attempts == 1 and t < 3.0
    return out

@scenario("12 скасування під час генерації", "cancelled, текст, що встиг прийти, лишився")
def s12():
    mock.DELAY_MS = 200
    d, ev, t, f = run_draft(on_first_delta=lambda draft: jobs.cancel(draft.draft_id))
    out = summarize(d, ev, t, f)
    out["_ok"] = d.status == "cancelled" and d.text and "cancelled" in out["events"] and t < 3
    return out

@scenario("13 скасування завершеної чернетки", "Finished (409), чернетка лишається done")
def s13():
    d, _, _, _ = run_draft()
    try:
        jobs.cancel(d.draft_id)
        return {"_ok": False, "status": d.status, "note": "cancel не відмовив"}
    except jobs.Finished as exc:
        return {"_ok": jobs.get(d.draft_id).status == "done", "status": d.status, "finished_as": exc.status}

@scenario("14 відкриття чернетки відтворює події", "повний журнал після завершення; reconnect з since")
def s14():
    d, ev, t, f = run_draft()
    full = list(jobs.subscribe(d.draft_id, 0, heartbeat=0.5))
    part = [e for e in jobs.subscribe(d.draft_id, 5, heartbeat=0.5) if e is not None]
    out = summarize(d, ev, t, f)
    out["_ok"] = len(full) == len(ev) and len(part) == len(ev) - 5 and part[0]["id"] == 6
    out["replayed_events"] = len(full)
    return out

@scenario("15 пʼять замовлень одночасно", "усі done; частина чекала слот")
def s15():
    mock.DELAY_MS = 60
    drafts = [jobs.start(SAMPLE, "burst") for _ in range(5)]
    results, queued = [], 0
    for draft in drafts:
        for event in jobs.subscribe(draft.draft_id, 0, heartbeat=1.0):
            if event and event["event"] == "status" and event["data"].get("status") == "queued":
                queued += 1
        results.append(jobs.get(draft.draft_id).status)
    return {"_ok": all(s == "done" for s in results) and queued > 0, "statuses": results, "queued_events": queued}

@scenario("16 обмеження частоти на клієнта", "4-й запит за ліміту 3 — RateLimited з Retry-After")
def s16():
    limits.PER_MINUTE = 3
    for _ in range(3):
        limits.acquire("ratetest")
    try:
        limits.acquire("ratetest")
        return {"_ok": False}
    except limits.RateLimited as exc:
        return {"_ok": 1 <= exc.retry_after <= 60, "retry_after": exc.retry_after}

@scenario("17 зайняті всі слоти — busy", "failed з видом busy, 1 спроба")
def s17():
    gateway.QUEUE_WAIT = 0.5
    held = [gateway._slots.acquire(), gateway._slots.acquire()]
    try:
        d, ev, t, f = run_draft()
    finally:
        gateway._slots.release()
        gateway._slots.release()
    out = summarize(d, ev, t, f)
    out["_ok"] = d.status == "failed" and d.error["kind"] == "busy" and d.attempts == 0
    return out

@scenario("18 секрет не потрапляє в помилку", "ключ відсутній у повідомленні про збій")
def s18():
    secret = "SECRET-KEY-123"
    gateway.PROVIDER = "openai"
    gateway.BASE_URL = "https://example.invalid/v1"
    gateway.API_KEY = secret
    d, ev, t, f = run_draft()
    dump = json.dumps(d.error, ensure_ascii=False) + json.dumps(ev, ensure_ascii=False)
    out = summarize(d, ev, t, f)
    out["_ok"] = secret not in dump and d.status == "failed"
    return out

def main() -> int:
    for runner in RUNNERS:
        runner()
    out = HERE / "results_scenarios.json"
    out.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    failed = [r["scenario"] for r in RESULTS if not r["pass"]]
    print(f"\nпройшло {len(RESULTS) - len(failed)} з {len(RESULTS)}; записано {out.name}")
    if failed:
        print("не пройшли:", "; ".join(failed))
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
