import json
import re
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"
TOLERANCE = Decimal("0.01")
VAT_RATE = Decimal("0.20")
MONTHS = {
    "січня": 1, "лютого": 2, "березня": 3, "квітня": 4, "травня": 5, "червня": 6,
    "липня": 7, "серпня": 8, "вересня": 9, "жовтня": 10, "листопада": 11, "грудня": 12,
}


@dataclass
class Issue:
    field: str
    rule: str
    message: str
    severity: str = "error"


@lru_cache(maxsize=1)
def load_reference() -> tuple[dict, list[dict]]:
    company = json.loads((REFERENCE_DIR / "company.json").read_text(encoding="utf-8"))
    suppliers = json.loads((REFERENCE_DIR / "suppliers.json").read_text(encoding="utf-8"))
    return company, suppliers


def money(value) -> Decimal | None:
    if value is None or value == "":
        return None
    text = str(value).replace(" ", "").replace("\u00a0", "").replace(",", ".")
    try:
        return Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"не число: {value!r}") from exc


def normalize_iban(value) -> str | None:
    if not value:
        return None
    return re.sub(r"[\s\-]", "", str(value)).upper()


def iban_checksum_ok(iban: str) -> bool:
    rearranged = iban[4:] + iban[:4]
    digits = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(digits) % 97 == 1


def edrpou_ok(code: str) -> bool:
    digits = [int(ch) for ch in code]
    first = sum(d * w for d, w in zip(digits[:7], (1, 2, 3, 4, 5, 6, 7))) % 11
    if first == 10:
        first = sum(d * w for d, w in zip(digits[:7], (3, 4, 5, 6, 7, 8, 9))) % 11
        first = 0 if first == 10 else first
    return first == digits[7]


def rnokpp_ok(code: str) -> bool:
    digits = [int(ch) for ch in code]
    total = sum(d * w for d, w in zip(digits[:9], (-1, 5, 7, 9, 4, 6, 10, 5, 7)))
    return (total % 11) % 10 == digits[9]


def normalize_name(value) -> str:
    text = str(value or "")
    for apostrophe in ("ʼ", "’", "‘", "`", "´"):
        text = text.replace(apostrophe, "'")
    text = re.sub(r"[«»\"]", "", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def parse_date(value) -> date | None:
    if not value:
        return None
    text = str(value).strip().lower()
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text)
    if match:
        return _safe_date(*map(int, match.groups()))
    match = re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", text)
    if match:
        day, month, year = map(int, match.groups())
        return _safe_date(year, month, day)
    match = re.fullmatch(r"(\d{1,2})\s+([а-яіїєґ]+)\s+(\d{4})(?:\s*р\.?)?", text)
    if match and match.group(2) in MONTHS:
        return _safe_date(int(match.group(3)), MONTHS[match.group(2)], int(match.group(1)))
    return None


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _get(document: dict, path: str):
    node = document
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _close(a: Decimal, b: Decimal) -> bool:
    return abs(a - b) <= TOLERANCE


def check(document: dict) -> list[Issue]:
    company, suppliers = load_reference()
    issues: list[Issue] = []

    doc_type = document.get("document_type")
    if doc_type != "рахунок":
        issues.append(Issue("document_type", "document_type",
                            f"Документ визначено як «{doc_type}», а не рахунок на оплату.", "error"))

    supplier = document.get("supplier") or {}
    buyer = document.get("buyer") or {}
    items = document.get("items") or []
    registry = next((s for s in suppliers if s["code"] == supplier.get("code")), None)
    payer = registry["vat_payer"] if registry else None

    required = {
        "number": document.get("number"),
        "date": document.get("date"),
        "supplier.name": supplier.get("name"),
        "supplier.code": supplier.get("code"),
        "supplier.iban": supplier.get("iban"),
        "buyer.code": buyer.get("code"),
        "total_without_vat": document.get("total_without_vat"),
        "total": document.get("total"),
    }
    if payer:
        required["vat"] = document.get("vat")
    for name, value in required.items():
        if value in (None, ""):
            issues.append(Issue(name, "missing_required", f"Не вказано: {name}.", "error"))
    if not items:
        issues.append(Issue("items", "missing_required", "Немає жодної позиції.", "error"))
    for n, item in enumerate(items):
        for key in ("name", "quantity", "price", "amount"):
            if item.get(key) in (None, ""):
                issues.append(Issue(f"items.{n}.{key}", "missing_required",
                                    f"У рядку {n + 1} не вказано: {key}.", "error"))
        if not item.get("unit"):
            issues.append(Issue(f"items.{n}.unit", "item_unit", f"У рядку {n + 1} не вказано одиницю.", "warning"))

    code = supplier.get("code")
    if code:
        if len(code) == 8 and code.isdigit():
            if not edrpou_ok(code):
                issues.append(Issue("supplier.code", "supplier_code",
                                    "Контрольний розряд ЄДРПОУ не сходиться: код, імовірно, прочитано з помилкою.", "error"))
        elif len(code) == 10 and code.isdigit():
            if not rnokpp_ok(code):
                issues.append(Issue("supplier.code", "supplier_code",
                                    "Контрольний розряд РНОКПП не сходиться: код, імовірно, прочитано з помилкою.", "error"))
        else:
            issues.append(Issue("supplier.code", "supplier_code",
                                "Код постачальника має бути 8 цифр (ЄДРПОУ) або 10 (РНОКПП).", "error"))

    iban = normalize_iban(supplier.get("iban"))
    if iban:
        if not (re.fullmatch(r"UA\d{27}", iban)):
            issues.append(Issue("supplier.iban", "iban_format",
                                "IBAN не має формату українського (UA + 27 цифр).", "error"))
        elif not iban_checksum_ok(iban):
            issues.append(Issue("supplier.iban", "iban_checksum",
                                "Контрольне число IBAN не сходиться: хибна або переставлена цифра.", "error"))
    if code and registry is None:
        issues.append(Issue("supplier.code", "supplier_unknown",
                            "Постачальника з таким кодом немає в довіднику.", "error"))
    if registry:
        if iban and iban != registry["iban"]:
            issues.append(Issue("supplier.iban", "iban_registry",
                                "IBAN не збігається з довідником постачальника: реквізити змінено чи прочитано з помилкою.",
                                "error"))
        if normalize_name(supplier.get("name")) != normalize_name(registry["name"]):
            issues.append(Issue("supplier.name", "supplier_name",
                                "Назва не збігається з довідником.", "warning"))

    if buyer.get("code") and buyer.get("code") != company["code"]:
        issues.append(Issue("buyer.code", "buyer",
                            "Рахунок виставлено не на нашу компанію.", "error"))
    elif buyer.get("name") and normalize_name(buyer.get("name")) != normalize_name(company["name"]):
        issues.append(Issue("buyer.name", "buyer",
                            "Назва покупця не збігається з нашою компанією.", "error"))

    total_wo = money(document.get("total_without_vat"))
    vat = money(document.get("vat"))
    total = money(document.get("total"))

    line_amounts = []
    for n, item in enumerate(items):
        try:
            qty = money(str(item.get("quantity")).replace(",", ".")) if item.get("quantity") not in (None, "") else None
            price = money(item.get("price"))
            amount = money(item.get("amount"))
        except ValueError:
            issues.append(Issue(f"items.{n}.amount", "arithmetic_line",
                                f"Рядок {n + 1}: число не читається.", "error"))
            continue
        if amount is not None:
            line_amounts.append(amount)
        if qty is not None and price is not None and amount is not None and not _close(qty * price, amount):
            issues.append(Issue(f"items.{n}.amount", "arithmetic_line",
                                f"Рядок {n + 1}: кількість × ціна ≠ сума ({qty} × {price} ≠ {amount}).", "error"))

    if total_wo is not None and items and len(line_amounts) == len(items):
        if not _close(sum(line_amounts, Decimal("0")), total_wo):
            issues.append(Issue("total_without_vat", "arithmetic_sum",
                                "Сума рядків не дорівнює «разом без ПДВ».", "error"))

    if total_wo is not None and vat is not None:
        if payer is False:
            if vat != 0:
                issues.append(Issue("vat", "vat_status",
                                    "Постачальник не є платником ПДВ, а ПДВ у рахунку є.", "error"))
        elif not _close(total_wo * VAT_RATE, vat):
            expected = (total_wo * VAT_RATE).quantize(Decimal("0.01"), ROUND_HALF_UP)
            issues.append(Issue("vat", "arithmetic_vat",
                                f"ПДВ не дорівнює 20 % від суми без ПДВ (має бути {expected}).", "error"))

    if total is not None and total_wo is not None:
        expected_total = total_wo + (vat or Decimal("0"))
        if not _close(expected_total, total):
            issues.append(Issue("total", "arithmetic_total",
                                "«Усього до сплати» не дорівнює сумі без ПДВ плюс ПДВ.", "error"))

    today = date.today()
    issue_date = parse_date(document.get("date"))
    if document.get("date") and issue_date is None:
        issues.append(Issue("date", "dates", "Дата не розпізнана.", "error"))
    if issue_date and issue_date > today:
        issues.append(Issue("date", "dates", "Дата рахунку з майбутнього.", "error"))
    valid_raw = document.get("valid_until")
    if valid_raw:
        valid_until = parse_date(valid_raw)
        if valid_until is None:
            issues.append(Issue("valid_until", "dates", "Строк дії не розпізнано.", "error"))
        elif issue_date and valid_until < issue_date:
            issues.append(Issue("valid_until", "dates", "Строк дії раніше дати рахунку.", "error"))

    return issues
