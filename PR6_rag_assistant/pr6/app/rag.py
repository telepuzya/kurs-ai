import re
import time
from dataclasses import dataclass, field

from . import llm
from .index import Hit, SearchIndex
from .keyword import KeywordIndex
from .retrieval import Source, build_context, retrieve

NOT_FOUND_TEXT = "У базі знань магазину про це немає відповіді. Зверніться до служби підтримки."
SAFE_TEXT = "Не вдалося підтвердити відповідь за базою знань. Зверніться до служби підтримки."
MAX_ATTEMPTS = 2
NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
BRACKET_REF = re.compile(r"\[\d+\]")
GROUNDING_REPAIR = (
    "Відповідь не пройшла перевірку: {detail}. Посилайся лише на номери фрагментів із контексту, "
    "числа бери тільки з процитованих фрагментів; якщо відповіді в них немає, постав found = false "
    "і порожній sources. Поверни лише JSON за схемою."
)


@dataclass
class Answer:
    text: str
    found: bool
    sources: list[Source] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def _number_in(number: str, haystack: str) -> bool:
    pattern = r"(?<!\d)" + re.escape(number) + r"(?!\d)"
    return re.search(pattern, haystack) is not None


def check(result: dict, sources: list[Source], question: str) -> list[str]:
    problems: list[str] = []
    known = {s.ref for s in sources}
    cited = sorted(set(result["sources"]))

    unknown = [ref for ref in cited if ref not in known]
    if unknown:
        problems.append(f"посилання на неіснуючі фрагменти: {unknown}; є лише {sorted(known)}")

    if result["found"]:
        if not cited:
            problems.append("відповідь позначена як знайдена, але джерел не вказано")
        basis = " ".join(s.chunk.text for s in sources if s.ref in cited)
    else:
        if cited:
            problems.append("відповідь позначена як не знайдена, але джерела вказано")
        basis = " ".join(s.chunk.text for s in sources)

    allowed = basis + " " + question
    text = BRACKET_REF.sub(" ", result["answer"])
    missing = [n for n in NUMBER.findall(text) if not _number_in(n, allowed)]
    if missing:
        problems.append("числа, яких немає у фрагментах: " + ", ".join(dict.fromkeys(missing)))
    return problems


def answer(
    question: str,
    index: SearchIndex,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None,
) -> Answer:
    started = time.perf_counter()
    hits = retrieve(question, index, keyword_index, filters)
    retrieval_seconds = round(time.perf_counter() - started, 4)

    context, sources = build_context(hits) if hits else ("", [])
    if not sources:
        return Answer(text=NOT_FOUND_TEXT, found=False, elapsed={"retrieval": retrieval_seconds, "generation": 0.0})

    shown = [Hit(chunk=s.chunk, score=s.score) for s in sources]
    feedback: list[dict] | None = None
    generation = 0.0
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    model = None
    reply: dict = {}

    for _ in range(MAX_ATTEMPTS):
        reply = llm.ask(question, context, feedback)
        generation += reply["elapsed"]
        usage["prompt_tokens"] += reply["usage"]["prompt_tokens"]
        usage["completion_tokens"] += reply["usage"]["completion_tokens"]
        model = reply["model"]
        problems = check(reply["result"], sources, question)
        if not problems:
            break
        feedback = [
            {"role": "assistant", "content": reply["raw"]},
            {"role": "user", "content": GROUNDING_REPAIR.format(detail="; ".join(problems))},
        ]
    else:
        return Answer(
            text=SAFE_TEXT,
            found=False,
            retrieved=shown,
            model=model,
            elapsed={"retrieval": retrieval_seconds, "generation": round(generation, 4)},
            usage=usage,
        )

    result = reply["result"]
    cited = set(result["sources"]) if result["found"] else set()
    return Answer(
        text=result["answer"],
        found=result["found"],
        sources=[s for s in sources if s.ref in cited],
        retrieved=shown,
        model=model,
        elapsed={"retrieval": retrieval_seconds, "generation": round(generation, 4)},
        usage=usage,
    )
