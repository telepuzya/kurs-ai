import math
import os
from collections import Counter
from dataclasses import dataclass

from dotenv import load_dotenv

from . import embeddings
from . import index as vec_index
from . import keyword as kw_index
from .documents import Chunk, FilterError
from .index import Hit, SearchIndex
from .keyword import KeywordIndex

load_dotenv()

CONTEXT_CHUNKS = int(os.getenv("RAG_CONTEXT_CHUNKS", "4"))
CONTEXT_BUDGET = int(os.getenv("RAG_CONTEXT_BUDGET", "1500"))
MAX_PER_DOC = int(os.getenv("RAG_MAX_PER_DOC", "2"))
RETRIEVAL_MODE = os.getenv("RAG_RETRIEVAL", "semantic").strip().lower()

RRF_K = 60
CHARS_PER_TOKEN = 2.5
LABEL_OVERHEAD_TOKENS = 8
INTERNAL_AUDIENCE = "персонал"
ARCHIVE_STATUS = "архів"
RESERVED_FIELDS = ("audience", "status")


class RetrievalError(Exception):
    pass


@dataclass
class Source:
    ref: int
    chunk: Chunk
    score: float


def _tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _key(hit: Hit) -> tuple:
    return (hit.chunk.source, hit.chunk.metadata.get("position"))


def _fuse(semantic: list[Hit], lexical: list[Hit]) -> list[Hit]:
    scores: dict = {}
    first: dict = {}
    for ranking in (semantic, lexical):
        for rank, hit in enumerate(ranking, start=1):
            key = _key(hit)
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
            first.setdefault(key, hit)
    ordered = sorted(scores, key=lambda key: -scores[key])
    return [Hit(chunk=first[key].chunk, score=round(scores[key], 4)) for key in ordered]


def retrieve(
    query: str,
    index: SearchIndex,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None,
) -> list[Hit]:
    user_filters = dict(filters or {})
    reserved = [key for key in user_filters if key in RESERVED_FIELDS]
    if reserved:
        raise FilterError("це поле керує сервіс, а не пошук: " + ", ".join(reserved))

    exclude = {"audience": INTERNAL_AUDIENCE, "status": ARCHIVE_STATUS}
    candidates = vec_index.DEFAULT_TOP_K

    try:
        vector = embeddings.embed_query(query)
    except Exception as exc:
        raise RetrievalError("Не вдалося обчислити вектор питання.") from exc

    semantic = vec_index.search(
        index,
        vector,
        top_k=candidates,
        filters=user_filters or None,
        threshold=vec_index.SIMILARITY_THRESHOLD,
        exclude=exclude,
    )
    if not semantic:
        return []
    if RETRIEVAL_MODE != "hybrid" or keyword_index is None:
        return semantic

    lexical = kw_index.search(
        keyword_index,
        query,
        top_k=candidates,
        filters=user_filters or None,
        exclude=exclude,
    )
    return _fuse(semantic, lexical)[:candidates]


def _label(chunk: Chunk) -> str:
    meta = chunk.metadata
    parts = [
        f"джерело: {chunk.source}",
        f"документ: {meta.get('title', '')}",
        f"розділ: {meta.get('heading', '')}",
    ]
    if meta.get("updated"):
        parts.append(f"редакція: {meta['updated']}")
    return " · ".join(parts)


def _for_model(chosen: list[Hit]) -> list[Hit]:
    if len(chosen) <= 2:
        return chosen
    return [chosen[0]] + chosen[2:] + [chosen[1]]


def build_context(hits: list[Hit], budget: int = CONTEXT_BUDGET) -> tuple[str, list[Source]]:
    chosen: list[Hit] = []
    per_doc: Counter = Counter()
    used = 0
    for hit in hits:
        if len(chosen) >= CONTEXT_CHUNKS:
            break
        source = hit.chunk.source
        if per_doc[source] >= MAX_PER_DOC:
            continue
        cost = _tokens(_label(hit.chunk)) + _tokens(hit.chunk.text) + LABEL_OVERHEAD_TOKENS
        if used + cost > budget:
            continue
        chosen.append(hit)
        per_doc[source] += 1
        used += cost

    blocks: list[str] = []
    sources: list[Source] = []
    for ref, hit in enumerate(_for_model(chosen), start=1):
        blocks.append(f"[{ref}] {_label(hit.chunk)}\n{hit.chunk.text}")
        sources.append(Source(ref=ref, chunk=hit.chunk, score=hit.score))
    return "\n\n---\n\n".join(blocks), sources
