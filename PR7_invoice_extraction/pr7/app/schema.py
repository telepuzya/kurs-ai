from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

MONEY = r"^-?\d{1,3}(?:[ \u00a0]\d{3})*(?:[.,]\d{1,2})?$|^-?\d+(?:[.,]\d{1,2})?$"
QUANTITY = r"^\d+(?:[.,]\d+)?$"

Money = Annotated[str, StringConstraints(pattern=MONEY, max_length=30)]
Quantity = Annotated[str, StringConstraints(pattern=QUANTITY, max_length=20)] | int
Text = Annotated[str, StringConstraints(max_length=300)]
Short = Annotated[str, StringConstraints(max_length=60)]


class InvalidAnswer(Exception):
    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class Supplier(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Text | None
    code: Short | None
    iban: Short | None


class Buyer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Text | None
    code: Short | None


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Text | None
    unit: Short | None
    quantity: Quantity | None
    price: Money | None
    amount: Money | None


class Invoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_type: Literal["рахунок", "видаткова накладна", "інший"]
    number: Short | None
    date: Short | None
    valid_until: Short | None
    supplier: Supplier
    buyer: Buyer
    items: list[Item] = Field(max_length=60)
    total_without_vat: Money | None
    vat: Money | None
    total: Money | None
    unreadable: list[Short] = Field(default_factory=list, max_length=30)


def output_schema() -> dict:
    return Invoice.model_json_schema()


def _describe(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        where = ".".join(str(item) for item in error["loc"]) or "відповідь"
        parts.append(f"{where}: {error['msg']}")
    return "; ".join(parts[:12])


def validate(raw: str) -> dict:
    try:
        invoice = Invoice.model_validate_json((raw or "").strip())
    except ValidationError as exc:
        raise InvalidAnswer(_describe(exc)) from exc
    return invoice.model_dump()
