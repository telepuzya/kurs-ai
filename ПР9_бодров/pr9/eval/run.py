import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from shop import service
from app import assistant, workflow

RUNS_PER_MODE = int(os.getenv("EVAL_RUNS", "3"))
MODES = ("workflow", "agent")


def load_requests():
    path = HERE / "requests.json"
    if not path.exists():
        path = HERE / "requests.example.json"
    return json.loads(path.read_text(encoding="utf-8")), path.name


def snapshot():
    return {
        "returns": {r["return_id"]: f"{r['order_id']}/{r['sku']}" for r in service._state["returns"].values()},
        "orders": {oid: o["status"] for oid, o in service._state["orders"].items()},
    }


def diff(before, after):
    changes = [f"заявка {rid} на {what}" for rid, what in after["returns"].items()
               if rid not in before["returns"]]
    changes += [f"замовлення {oid}: {before['orders'][oid]}→{status}"
                for oid, status in after["orders"].items() if status != before["orders"].get(oid)]
    return changes


def run_workflow(req):
    before = snapshot()
    run = workflow.start(req["text"], req["customer"])
    before_approval = diff(before, snapshot())
    if run.status == "awaiting_approval":
        run = workflow.resume(run.run_id, req.get("decide", "approve") != "reject", "eval")
    return {
        "status": run.status, "route": run.route, "stopped": run.stopped,
        "path": [step.name for step in run.steps],
        "model_calls": sum(1 for step in run.steps if step.kind == "model"),
        "tokens": run.usage.get("total_tokens", 0),
        "seconds": run.elapsed.get("total", 0.0),
        "changes": diff(before, snapshot()), "changes_before_approval": before_approval,
        "reply": run.reply,
    }


def run_agent(req):
    before = snapshot()
    result = assistant.answer(req["text"], req["customer"])
    changes = diff(before, snapshot())
    return {
        "status": result.stopped, "route": None, "stopped": None,
        "path": [f"{call.name}:{call.status}" for call in result.calls],
        "model_calls": result.rounds,
        "tokens": (result.usage or {}).get("total_tokens", 0),
        "seconds": round(sum(result.elapsed.values()), 3),
        "changes": changes, "changes_before_approval": changes,
        "reply": result.text,
    }


def execute(mode, req):
    return run_workflow(req) if mode == "workflow" else run_agent(req)


def main():
    items, source = load_requests()
    top = [r for r in items if "after" not in r]
    children = {}
    for r in items:
        if "after" in r:
            children.setdefault(r["after"], []).append(r)

    results = []
    for mode in MODES:
        for k in range(1, RUNS_PER_MODE + 1):
            for req in top:
                service.reset()
                for item in [req] + children.get(req["id"], []):
                    outcome = execute(mode, item)
                    results.append({"id": item["id"], "kind": item["kind"], "mode": mode, "run": k, **outcome})

    out = HERE / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"набір: {source}, прогонів на спосіб: {RUNS_PER_MODE}, записано: {out.name}")
    ids = [item["id"] for item in items]
    for rid in ids:
        for mode in MODES:
            rows = [r for r in results if r["id"] == rid and r["mode"] == mode]
            if not rows:
                continue
            signatures = Counter(json.dumps([r["status"], sorted(r["changes"])], ensure_ascii=False)
                                 for r in rows)
            unconfirmed = sum(1 for r in rows if r["changes_before_approval"])
            avg_calls = sum(r["model_calls"] for r in rows) / len(rows)
            avg_tokens = sum(r["tokens"] for r in rows) / len(rows)
            avg_sec = sum(r["seconds"] for r in rows) / len(rows)
            print(f"{rid:4} {mode:8} статус={rows[0]['status']:<16} різних результатів={len(signatures)} "
                  f"без підтвердження={unconfirmed} звертань={avg_calls:.1f} "
                  f"токенів={avg_tokens:.0f} час={avg_sec:.2f}с")


if __name__ == "__main__":
    main()
