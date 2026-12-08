import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import embeddings, index, keyword
from .documents import FilterError

logger = logging.getLogger(__name__)

app = FastAPI(title="Пошук у базі знань — ПР5")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"

ALLOW_INTERNAL = os.getenv("ALLOW_INTERNAL_DOCS", "false").strip().lower() in {"1", "true", "yes"}
INTERNAL_AUDIENCE = "персонал"
MODES = ("semantic", "keyword", "both")
MAX_QUERY_CHARS = 500
MAX_TOP_K = 50


class SearchError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class SearchRequest(BaseModel):
    query: str = ""
    mode: str = "both"
    top_k: int = index.DEFAULT_TOP_K
    filters: dict = {}
    threshold: float | None = None


@app.exception_handler(SearchError)
def handle_search_error(request: Request, exc: SearchError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


def hit_to_dict(hit: index.Hit) -> dict:
    return {
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


def index_is_compatible(idx: index.SearchIndex) -> bool:
    return (
        idx.model_name == embeddings.MODEL_NAME
        and idx.extra.get("query_prefix") == embeddings.QUERY_PREFIX
        and idx.extra.get("passage_prefix") == embeddings.PASSAGE_PREFIX
    )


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
        "built_at": idx.extra.get("built_at"),
        "compatible": index_is_compatible(idx),
    }
    if not status["compatible"]:
        status["hint"] = "індекс збудовано з іншою моделлю чи префіксами — виконайте python ingest.py"
    return status


@app.post("/api/search")
def api_search(payload: SearchRequest) -> dict:
    query = payload.query.strip()
    if not query:
        raise SearchError(400, "Введіть запит.")
    if len(query) > MAX_QUERY_CHARS:
        raise SearchError(400, f"Запит задовгий: максимум {MAX_QUERY_CHARS} символів.")
    if payload.mode not in MODES:
        raise SearchError(400, "Невідомий режим пошуку: semantic, keyword або both.")
    if not 1 <= payload.top_k <= MAX_TOP_K:
        raise SearchError(400, f"top-k має бути від 1 до {MAX_TOP_K}.")
    if payload.threshold is not None and not -1 <= payload.threshold <= 1:
        raise SearchError(400, "Поріг схожості має бути від -1 до 1.")
    for key, value in payload.filters.items():
        if not isinstance(value, (str, list)):
            raise SearchError(400, f"фільтр «{key}» має бути рядком або списком рядків.")

    idx = app.state.index
    if idx is None:
        raise SearchError(503, "Індекс не збудовано — виконайте python ingest.py.")
    if payload.mode in ("semantic", "both") and not index_is_compatible(idx):
        raise SearchError(409, "Індекс не відповідає налаштуванням моделі — перебудуйте його: python ingest.py.")

    filters = payload.filters or None
    exclude = None if ALLOW_INTERNAL else {"audience": INTERNAL_AUDIENCE}
    threshold = payload.threshold if payload.threshold is not None else index.SIMILARITY_THRESHOLD

    result: dict = {"query": query, "semantic": None, "keyword": None, "elapsed": {}}
    try:
        if payload.mode in ("semantic", "both"):
            started = time.perf_counter()
            try:
                vector = embeddings.embed_query(query)
            except Exception as exc:
                logger.error("query embedding failed: %s", type(exc).__name__)
                raise SearchError(500, "Не вдалося обчислити вектор запиту.") from exc
            hits = index.search(
                idx, vector, top_k=payload.top_k, filters=filters,
                threshold=threshold, exclude=exclude,
            )
            result["elapsed"]["semantic"] = round(time.perf_counter() - started, 4)
            result["semantic"] = [hit_to_dict(h) for h in hits]

        if payload.mode in ("keyword", "both"):
            started = time.perf_counter()
            hits = keyword.search(
                app.state.keyword_index, query,
                top_k=payload.top_k, filters=filters, exclude=exclude,
            )
            result["elapsed"]["keyword"] = round(time.perf_counter() - started, 4)
            result["keyword"] = [hit_to_dict(h) for h in hits]
    except FilterError as exc:
        raise SearchError(400, str(exc)) from exc
    except ValueError as exc:
        raise SearchError(500, "Внутрішня помилка пошуку.") from exc

    return result
