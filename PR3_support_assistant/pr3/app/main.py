from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import llm

app = FastAPI(title="Помічник служби підтримки — ПР3")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
CONTEXT_FILE = Path(__file__).parent.parent / "context.md"


class Question(BaseModel):
    question: str = ""


@app.exception_handler(llm.LLMError)
def handle_llm_error(request: Request, exc: llm.LLMError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


def load_context() -> str:
    try:
        return CONTEXT_FILE.read_text(encoding="utf-8")
    except OSError as exc:
        raise llm.LLMError("Правила магазину тимчасово недоступні.", 500) from exc


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/ask")
def api_ask(payload: Question):
    return llm.ask(payload.question, load_context())
