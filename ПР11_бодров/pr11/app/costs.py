import math
import os

from dotenv import load_dotenv

load_dotenv()

PRICE_INPUT = float(os.getenv("LLM_PRICE_INPUT_PER_1M", "0.30"))
PRICE_OUTPUT = float(os.getenv("LLM_PRICE_OUTPUT_PER_1M", "2.50"))
_cached_env = os.getenv("LLM_PRICE_CACHED_INPUT_PER_1M", "")
PRICE_CACHED_INPUT = float(_cached_env) if _cached_env else PRICE_INPUT * 0.25
MOCK_BILLABLE = os.getenv("MOCK_BILLABLE", "1") == "1"
CHARS_PER_TOKEN = float(os.getenv("TOKEN_CHARS_ESTIMATE", "3"))
CURRENCY = "USD"


def settings() -> dict:
    return {
        "input_per_1m": PRICE_INPUT,
        "output_per_1m": PRICE_OUTPUT,
        "cached_input_per_1m": PRICE_CACHED_INPUT,
        "mock_billable": MOCK_BILLABLE,
        "chars_per_token_estimate": CHARS_PER_TOKEN,
        "currency": CURRENCY,
    }


def tokens_for_text(text: str | None) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN) if text else 0


def prompt_tokens_for(messages: list[dict]) -> int:
    return tokens_for_text(" ".join(str(m.get("content", "")) for m in messages))


def _usd(prompt: int, cached: int, completion: int) -> float:
    return ((prompt - cached) * PRICE_INPUT + cached * PRICE_CACHED_INPUT + completion * PRICE_OUTPUT) / 1_000_000


def estimate(usage: dict | None, *, provider: str, model: str | None = None, text: str | None = None,
             prompt_tokens: int | None = None, billed: bool = True) -> tuple[float, bool]:
    if provider == "mock" and not MOCK_BILLABLE:
        return 0.0, False
    if not billed and not usage:
        return 0.0, False
    usage = usage or {}
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    cached = usage.get("cached_tokens") or 0
    estimated = provider == "mock" or prompt is None or completion is None
    if prompt is None:
        prompt = prompt_tokens if prompt_tokens is not None else 0
    if completion is None:
        completion = tokens_for_text(text)
    cached = min(int(cached), int(prompt))
    return round(_usd(int(prompt), cached, int(completion)), 9), estimated


def worst_case(messages: list[dict], max_tokens: int, provider: str) -> float:
    if provider == "mock" and not MOCK_BILLABLE:
        return 0.0
    return round(_usd(prompt_tokens_for(messages), 0, max_tokens), 9)
