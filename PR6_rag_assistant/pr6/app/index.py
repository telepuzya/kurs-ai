import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from . import embeddings
from .documents import CHUNK_OVERLAP, CHUNK_SIZE, Chunk, check_filters, matches

load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"

DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
SIMILARITY_THRESHOLD: float | None = float(_threshold) if _threshold else None


class IndexNotBuiltError(Exception):
    pass


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str) -> SearchIndex:
    if not chunks:
        raise ValueError("немає фрагментів для індексу")
    if len(chunks) != len(vectors):
        raise ValueError(f"фрагментів {len(chunks)}, векторів {len(vectors)}")
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms
    extra = {
        "dim": int(matrix.shape[1]),
        "query_prefix": embeddings.QUERY_PREFIX,
        "passage_prefix": embeddings.PASSAGE_PREFIX,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return SearchIndex(chunks=list(chunks), vectors=matrix, model_name=model_name, extra=extra)


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "vectors.npy", index.vectors)
    rows = [{"text": c.text, "source": c.source, "metadata": c.metadata} for c in index.chunks]
    (path / "chunks.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {"model_name": index.model_name, "count": len(index), **index.extra}
    (path / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load(path: Path = INDEX_DIR) -> SearchIndex:
    meta_file = path / "meta.json"
    if not meta_file.exists():
        raise IndexNotBuiltError("індекс не збудовано — виконайте python ingest.py")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    vectors = np.load(path / "vectors.npy")
    rows = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
    chunks = [Chunk(text=r["text"], source=r["source"], metadata=r["metadata"]) for r in rows]
    if len(chunks) != len(vectors) or len(chunks) != meta.get("count"):
        raise IndexNotBuiltError("індекс пошкоджено — перебудуйте: python ingest.py")
    extra = {k: v for k, v in meta.items() if k not in ("model_name", "count")}
    return SearchIndex(chunks=chunks, vectors=vectors, model_name=meta["model_name"], extra=extra)


def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    threshold: float | None = SIMILARITY_THRESHOLD,
    exclude: dict | None = None,
) -> list[Hit]:
    check_filters(index.chunks, filters)
    query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    if query.shape[0] != index.vectors.shape[1]:
        raise ValueError("розмірність запиту не збігається з індексом")
    norm = float(np.linalg.norm(query))
    if norm == 0 or top_k <= 0:
        return []
    query = query / norm

    scores = index.vectors @ query
    allowed = [i for i, c in enumerate(index.chunks) if matches(c.metadata, filters, exclude)]
    ranked = sorted(allowed, key=lambda i: -float(scores[i]))

    hits: list[Hit] = []
    for i in ranked:
        score = float(scores[i])
        if threshold is not None and score < threshold:
            break
        hits.append(Hit(chunk=index.chunks[i], score=round(score, 4)))
        if len(hits) >= top_k:
            break
    return hits
