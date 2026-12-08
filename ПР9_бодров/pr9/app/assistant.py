import json
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from . import llm, tools

load_dotenv()

MAX_ROUNDS = int(os.getenv("TOOL_MAX_ROUNDS", "3"))
LIMIT_TEXT = "Не вдалося завершити відповідь у межах кроків. Спробуйте ще раз або зверніться до оператора."
FAILED_TEXT = "Не вдалося отримати відповідь через технічну помилку. Спробуйте пізніше."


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


def _tool_message(result):
    if result.status == "ok":
        return {"status": "ok", "content": result.content}
    return {"status": result.status, "reason": result.reason}


def answer(question, customer_id):
    ctx = tools.Context(customer_id=customer_id)
    specs = tools.specs()
    messages = llm.build_messages(question)
    calls = []
    rounds = 0
    model_name = None
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    elapsed = {"model": 0.0, "tools": 0.0}

    def finish(text, stopped):
        return Answer(text=text, calls=calls, rounds=rounds, stopped=stopped, model=model_name,
                      elapsed={key: round(value, 3) for key, value in elapsed.items()},
                      usage=usage)

    for round_no in range(1, MAX_ROUNDS + 1):
        rounds = round_no
        try:
            reply = llm.chat(messages, specs)
        except llm.LLMError:
            return finish(FAILED_TEXT, "error")
        model_name = reply["model"]
        elapsed["model"] += reply["elapsed"]
        for key in usage:
            usage[key] += reply["usage"][key]
        if not reply["tool_calls"]:
            return finish(reply["content"].strip(), "answer")
        messages.append(reply["message"])
        for call in reply["tool_calls"]:
            started = time.perf_counter()
            result = tools.call(call["name"], call["arguments"], ctx)
            spent = time.perf_counter() - started
            elapsed["tools"] += spent
            calls.append(ToolTrace(
                round=round_no, name=call["name"], arguments=call["arguments"], status=result.status,
                reason=result.reason,
                result=result.content if result.status == "ok" else {"error": result.status, "reason": result.reason},
                elapsed=round(spent, 3)))
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(_tool_message(result), ensure_ascii=False)})
    return finish(LIMIT_TEXT, "limit")
