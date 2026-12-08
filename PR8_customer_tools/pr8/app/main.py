from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from shop import service

from . import assistant, llm, tools

app = FastAPI(title="Помічник клієнта — ПР8")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
MAX_QUESTION_CHARS = 1000


class AskRequest(BaseModel):
    customer_id: str
    question: str


class ConfirmRequest(BaseModel):
    customer_id: str
    proposal_id: str


def answer_to_dict(result: assistant.Answer) -> dict:
    return {
        "answer": result.text,
        "calls": [asdict(call) for call in result.calls],
        "rounds": result.rounds,
        "stopped": result.stopped,
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


def _known_customer(customer_id: str) -> bool:
    return any(c["customer_id"] == customer_id for c in service.list_customers())


@app.exception_handler(llm.LLMError)
def handle_llm_error(request: Request, exc: llm.LLMError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/customers")
def api_customers() -> list[dict]:
    return service.list_customers()


@app.get("/api/tools")
def api_tools() -> list[dict]:
    return tools.specs()


@app.post("/api/reset")
def api_reset() -> dict:
    service.reset()
    tools.forget_proposals()
    return {"ok": True}


@app.post("/api/ask")
def api_ask(payload: AskRequest) -> dict:
    question = payload.question.strip()
    if not question:
        return JSONResponse(status_code=400, content={"detail": "Введіть питання."})
    if len(question) > MAX_QUESTION_CHARS:
        return JSONResponse(status_code=400,
                            content={"detail": f"Питання задовге: максимум {MAX_QUESTION_CHARS} символів."})
    if not _known_customer(payload.customer_id):
        return JSONResponse(status_code=400, content={"detail": "Невідомий клієнт."})
    result = assistant.answer(question, payload.customer_id)
    return answer_to_dict(result)


@app.post("/api/confirm")
def api_confirm(payload: ConfirmRequest):
    if not _known_customer(payload.customer_id):
        return JSONResponse(status_code=400, content={"detail": "Невідомий клієнт."})
    result = tools.confirm(payload.proposal_id, payload.customer_id)
    status = 200 if result.status == "ok" else (503 if result.status == "error" else 409)
    return JSONResponse(status_code=status, content=result.content)
