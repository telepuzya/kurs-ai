from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class InvalidAnswer(Exception):
    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class SupportAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reply: str = Field(min_length=1, max_length=1200)
    topic: Literal["delivery", "payment", "return", "warranty", "order", "support", "other"]
    grounded: bool
    needs_clarification: bool
    handoff_to_operator: bool
    order_number: str = Field(default="", pattern=r"^(\d{6})?$")


def output_schema() -> dict:
    return SupportAnswer.model_json_schema()


def _describe(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        where = ".".join(str(item) for item in error["loc"]) or "відповідь"
        parts.append(f"{where}: {error['msg']}")
    return "; ".join(parts)


def validate(raw: str) -> dict:
    try:
        answer = SupportAnswer.model_validate_json((raw or "").strip())
    except ValidationError as exc:
        raise InvalidAnswer(_describe(exc)) from exc
    return answer.model_dump()


def enforce(result: dict, user_texts: list[str]) -> dict:
    number = result["order_number"]
    if number and not any(number in text for text in user_texts):
        raise InvalidAnswer(f"номер замовлення {number} клієнт у розмові не називав")
    if not result["grounded"] and not result["needs_clarification"]:
        result["handoff_to_operator"] = True
    return result
