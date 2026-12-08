import time
from dataclasses import dataclass, field

from . import images, llm, rules
from .rules import Issue


@dataclass
class Result:
    decision: str
    reasons: list[str] = field(default_factory=list)
    document: dict | None = None
    issues: list[Issue] = field(default_factory=list)
    image: dict = field(default_factory=dict)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def decide(document: dict, issues: list[Issue]) -> tuple[str, list[str]]:
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]
    unreadable = document.get("unreadable") or []

    if document.get("document_type") != "рахунок":
        return "reject", [f"Це не рахунок на оплату: {document.get('document_type')}. Документ не йде в реєстр."]

    nothing_readable = (
        not document.get("items")
        and document.get("total") is None
        and (document.get("supplier") or {}).get("name") is None
    )
    if nothing_readable:
        return "reject", ["З документа не вдалося прочитати жодних даних."]

    if not errors and not unreadable:
        reasons = ["Усі перевірки пройдено: контрольні числа, арифметика і довідник сходяться."]
        reasons += [f"Попередження: {w.message}" for w in warnings]
        return "auto", reasons

    reasons = [f"Перевірити: {e.message}" for e in errors]
    if unreadable:
        reasons.append("Модель не змогла впевнено прочитати: " + ", ".join(unreadable) + ".")
    reasons += [f"Попередження: {w.message}" for w in warnings]
    return "review", reasons


def process(content: bytes) -> Result:
    started = time.perf_counter()
    prepared = images.prepare(content)
    prepared_at = time.perf_counter()

    extraction = llm.extract(prepared)
    extracted_at = time.perf_counter()

    document = extraction["result"]
    issues = rules.check(document)
    decision, reasons = decide(document, issues)
    checked_at = time.perf_counter()

    return Result(
        decision=decision,
        reasons=reasons,
        document=document,
        issues=issues,
        image={"original": prepared.original, "sent": prepared.sent},
        model=extraction["model"],
        elapsed={
            "prepare": round(prepared_at - started, 3),
            "extraction": round(extracted_at - prepared_at, 3),
            "checks": round(checked_at - extracted_at, 4),
        },
        usage=extraction["usage"],
    )
