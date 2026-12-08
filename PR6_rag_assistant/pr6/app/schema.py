from pydantic import BaseModel, ConfigDict, Field, ValidationError


class InvalidAnswer(Exception):
    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class RagAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1, max_length=1500)
    found: bool
    sources: list[int] = Field(default_factory=list, max_length=8)


def output_schema() -> dict:
    return RagAnswer.model_json_schema()


def _describe(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        where = ".".join(str(item) for item in error["loc"]) or "відповідь"
        parts.append(f"{where}: {error['msg']}")
    return "; ".join(parts)


def validate(raw: str) -> dict:
    try:
        answer = RagAnswer.model_validate_json((raw or "").strip())
    except ValidationError as exc:
        raise InvalidAnswer(_describe(exc)) from exc
    return answer.model_dump()
