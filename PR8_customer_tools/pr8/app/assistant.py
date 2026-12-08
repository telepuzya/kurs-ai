import json
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from . import llm, tools

load_dotenv()

MAX_ROUNDS = int(os.getenv("TOOL_MAX_ROUNDS", "3"))


@dataclass
class ToolTrace:
    round: int
    name: str
    arguments: str
    status: str
    reason: str | None = None
    result: dict | list | str | None = None
    elapsed: float | None = None


@dataclass
class Answer:
    text: str
    calls: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    stopped: str = "answer"
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def answer(question: str, customer_id: str) -> Answer:
    ctx = tools.Context(customer_id=customer_id)
    messages = llm.build_messages(question)
    specs = tools.specs()

    calls: list[ToolTrace] = []
    rounds = 0
    stopped = "answer"
    model = None
    model_seconds = 0.0
    tools_seconds = 0.0
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    text = ""

    while True:
        rounds += 1
        forced = rounds >= MAX_ROUNDS
        reply = llm.chat(messages, specs, tool_choice="none" if forced else "auto")
        model = reply["model"]
        model_seconds += reply["elapsed"]
        usage["prompt_tokens"] += reply["usage"]["prompt_tokens"]
        usage["completion_tokens"] += reply["usage"]["completion_tokens"]

        if not reply["tool_calls"]:
            text = reply["content"]
            break
        if forced:
            stopped = "limit"
            text = reply["content"]
            break

        messages.append(reply["message"])
        for number, requested in enumerate(reply["tool_calls"], start=1):
            call_id = requested["id"] or f"call_{rounds}_{number}"
            started = time.perf_counter()
            result = tools.call(requested["name"], requested["arguments"], ctx)
            elapsed = time.perf_counter() - started
            tools_seconds += elapsed
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(result.content, ensure_ascii=False),
            })
            calls.append(ToolTrace(
                round=rounds,
                name=requested["name"],
                arguments=requested["arguments"],
                status=result.status,
                reason=result.reason,
                result=result.content,
                elapsed=round(elapsed, 4),
            ))

    if stopped == "limit" or not text:
        if stopped == "answer" and not text:
            stopped = "empty"
        text = text or llm.LIMIT_REPLY

    return Answer(
        text=text,
        calls=calls,
        rounds=rounds,
        stopped=stopped,
        model=model,
        elapsed={"model": round(model_seconds, 3), "tools": round(tools_seconds, 4)},
        usage=usage,
    )
