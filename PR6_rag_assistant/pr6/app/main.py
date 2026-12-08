import logging
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import embeddings, index, keyword, llm, rag, retrieval
from .documents import FilterError

logger = logging.getLogger(__name__)

app = FastAPI(title="Помічник за базою знань — ПР6")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
MAX_QUESTION_CHARS = 1000


class ApiError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class AskRequest(BaseModel):
    question: str = ""
    filters: dict = {}


def hit_to_dict(hit: index.Hit) -> dict:
    return {
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


def answer_to_dict(result: rag.Answer) -> dict:
    return {
        "answer": result.text,
        "found": result.found,
        "sources": [
            {"ref": s.ref, "score": s.score, "source": s.chunk.source,
             "metadata": s.chunk.metadata, "text": s.chunk.text}
            for s in result.sources
        ],
        "retrieved": [hit_to_dict(h) for h in result.retrieved],
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


def index_is_compatible(idx: index.SearchIndex) -> bool:
    return (
        idx.model_name == embeddings.MODEL_NAME
        and idx.extra.get("query_prefix") == embeddings.QUERY_PREFIX
        and idx.extra.get("passage_prefix") == embeddings.PASSAGE_PREFIX
    )


@app.exception_handler(ApiError)
def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.exception_handler(llm.LLMError)
def handle_llm_error(request: Request, exc: llm.LLMError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.exception_handler(FilterError)
def handle_filter_error(request: Request, exc: FilterError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(retrieval.RetrievalError)
def handle_retrieval_error(request: Request, exc: retrieval.RetrievalError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": exc.args[0] if exc.args else "Помилка пошуку."})


@app.on_event("startup")
def load_indexes() -> None:
    app.state.index = None
    app.state.keyword_index = None
    try:
        app.state.index = index.load()
    except Exception as exc:
        print(f"Індекс не завантажено: {type(exc).__name__}: {exc}")
        return
    app.state.keyword_index = keyword.build(app.state.index.chunks)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    idx = app.state.index
    if idx is None:
        return {"ready": False, "hint": "індекс не збудовано — виконайте python ingest.py"}
    sources = {chunk.source for chunk in idx.chunks}
    status = {
        "ready": True,
        "chunks": len(idx),
        "documents": len(sources),
        "model": idx.model_name,
        "compatible": index_is_compatible(idx),
    }
    if not status["compatible"]:
        status["hint"] = "індекс збудовано з іншою моделлю ембедінгів — виконайте python ingest.py"
    return status


@app.post("/api/ask")
def api_ask(payload: AskRequest) -> dict:
    question = payload.question.strip()
    if not question:
        raise ApiError(400, "Введіть питання.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ApiError(400, f"Питання задовге: максимум {MAX_QUESTION_CHARS} символів.")
    for key, value in payload.filters.items():
        if not isinstance(value, (str, list)):
            raise ApiError(400, f"фільтр «{key}» має бути рядком або списком рядків.")

    idx = app.state.index
    if idx is None:
        raise ApiError(503, "Індекс не збудовано — виконайте python ingest.py.")
    if not index_is_compatible(idx):
        raise ApiError(409, "Індекс не відповідає налаштуванням моделі — перебудуйте його: python ingest.py.")

    result = rag.answer(
        question,
        idx,
        app.state.keyword_index,
        filters=payload.filters or None,
    )
    return answer_to_dict(result)
