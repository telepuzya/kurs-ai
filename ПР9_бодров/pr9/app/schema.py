import json

import jsonschema

KINDS = ("return", "cancel", "status", "other", "unclear")
REASONS = ("not_suitable", "defect", "wrong_item", "damaged", "unknown")
REASON_LABELS = {
    "not_suitable": "товар не підійшов",
    "defect": "несправність",
    "wrong_item": "прийшов не той товар",
    "damaged": "пошкоджено під час доставки",
}
MAX_TEXT = 300


class SchemaError(ValueError):
    pass


def request_schema():
    return {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": list(KINDS)},
            "order_number": {"type": ["string", "null"]},
            "item_text": {"type": ["string", "null"]},
            "reason": {"type": "string", "enum": list(REASONS)},
            "reason_text": {"type": ["string", "null"]},
            "several_actions": {"type": "boolean"},
        },
        "required": ["kind", "order_number", "item_text", "reason", "reason_text", "several_actions"],
        "additionalProperties": False,
    }


def _clean_text(value, field):
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    if len(value) > MAX_TEXT:
        raise SchemaError(f"поле {field} задовге")
    return value


def validate(raw):
    try:
        data = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"відповідь не є JSON ({type(exc).__name__})") from exc
    try:
        jsonschema.validate(data, request_schema())
    except jsonschema.ValidationError as exc:
        raise SchemaError(f"не відповідає схемі: {exc.message}") from exc
    number = data["order_number"]
    if number is not None:
        number = number.strip().lstrip("#№ ").strip()
        if number and not (number.isdigit() and 4 <= len(number) <= 8):
            raise SchemaError(f"«{number}» не схоже на номер замовлення")
    data["order_number"] = number or None
    data["item_text"] = _clean_text(data["item_text"], "item_text")
    data["reason_text"] = _clean_text(data["reason_text"], "reason_text")
    return data


def match_schema(order_ids, skus):
    return {
        "type": "object",
        "properties": {
            "order_id": {"type": ["string", "null"], "enum": [*order_ids, None]},
            "sku": {"type": ["string", "null"], "enum": [*skus, None]},
        },
        "required": ["order_id", "sku"],
        "additionalProperties": False,
    }


def match_validate(raw, order_ids, skus):
    try:
        data = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"відповідь не є JSON ({type(exc).__name__})") from exc
    try:
        jsonschema.validate(data, match_schema(order_ids, skus))
    except jsonschema.ValidationError as exc:
        raise SchemaError(f"не відповідає переліку: {exc.message}") from exc
    return data
