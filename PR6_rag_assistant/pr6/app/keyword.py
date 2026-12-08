import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from .documents import Chunk, check_filters, matches
from .index import DEFAULT_TOP_K, Hit

WORD = re.compile(r"[a-zа-яёъыэіїєґ0-9]+")
STEM_LENGTH = 5
MIN_WORD_LENGTH = 3
STOPWORDS = frozenset(
    "і й та а але або чи що як на в у з із зі до по за від для при про це цей ця ці "
    "той така так не ні є би б же ж то ми ви він вона воно вони я ти його її їх мені "
    "якщо коли де які який яка яке".split()
)


@dataclass
class KeywordIndex:
    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    cleaned = text.lower().replace("ʼ", "").replace("'", "").replace("’", "")
    tokens = []
    for word in WORD.findall(cleaned):
        has_digit = any(ch.isdigit() for ch in word)
        if not has_digit and (len(word) < MIN_WORD_LENGTH or word in STOPWORDS):
            continue
        if word.isalpha() and len(word) > STEM_LENGTH:
            word = word[:STEM_LENGTH]
        tokens.append(word)
    return tokens


def build(chunks: list[Chunk]) -> KeywordIndex:
    corpus = [tokenize(chunk.text) or ["_"] for chunk in chunks]
    return KeywordIndex(chunks=list(chunks), extra={"bm25": BM25Okapi(corpus)})


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    exclude: dict | None = None,
) -> list[Hit]:
    check_filters(index.chunks, filters)
    tokens = tokenize(query)
    if not tokens or top_k <= 0:
        return []
    scores = index.extra["bm25"].get_scores(tokens)
    ranked = sorted(range(len(scores)), key=lambda i: -float(scores[i]))

    hits: list[Hit] = []
    for i in ranked:
        score = float(scores[i])
        if score <= 0:
            break
        chunk = index.chunks[i]
        if not matches(chunk.metadata, filters, exclude):
            continue
        hits.append(Hit(chunk=chunk, score=round(score, 4)))
        if len(hits) >= top_k:
            break
    return hits
