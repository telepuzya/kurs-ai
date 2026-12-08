from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from shop import service

from . import assistant, workflow

app = FastAPI(title="Звернення клієнтів — ПР9")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
MAX_TEXT = 2000


class RequestIn(BaseModel):
    customer_id: str = Field(min_length=1, max_length=20)
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    mode: Literal["workflow", "agent"] = "workflow"


class DecisionIn(BaseModel):
    approve: bool
    comment: str = Field(default="", max_length=500)


def run_to_dict(run):
    data = asdict(run)
    data["mode"] = "workflow"
    data["limits"] = workflow.limits()
    return data


def answer_to_dict(result):
    return {
        "mode": "agent",
        "answer": result.text,
        "calls": [asdict(call) for call in result.calls],
        "rounds": result.rounds,
        "stopped": result.stopped,
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


def _known_customer(customer_id):
    return any(c["customer_id"] == customer_id for c in service.list_customers())


@app.get("/", response_class=HTMLResponse)
def page():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/customers")
def api_customers():
    return service.list_customers()


@app.post("/api/reset")
def api_reset():
    service.reset()
    return {"ok": True}


@app.post("/api/requests")
def api_create(payload: RequestIn):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Звернення порожнє")
    if not _known_customer(payload.customer_id):
        raise HTTPException(status_code=404, detail="Клієнта не знайдено")
    if payload.mode == "agent":
        return answer_to_dict(assistant.answer(text, payload.customer_id))
    return run_to_dict(workflow.start(text, payload.customer_id))


@app.get("/api/runs")
def api_runs(status: str | None = None):
    return [run_to_dict(run) for run in workflow.list_runs(status)]


@app.get("/api/runs/{run_id}")
def api_run(run_id: str):
    run = workflow.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Звернення не знайдено")
    return run_to_dict(run)


@app.post("/api/runs/{run_id}/decision")
def api_decision(run_id: str, payload: DecisionIn):
    try:
        run = workflow.resume(run_id, payload.approve, payload.comment)
    except workflow.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except workflow.Conflict as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return run_to_dict(run)
