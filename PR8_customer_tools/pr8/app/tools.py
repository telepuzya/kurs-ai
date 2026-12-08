import json
import os
import uuid
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from dotenv import load_dotenv
from jsonschema import Draft7Validator

from shop import service
from shop.service import (
    ORDER_STATUSES,
    RETURN_REASONS,
    RETURN_WINDOW_DAYS,
    InvalidRequest,
    NotFound,
    PolicyViolation,
    ShopError,
    Unavailable,
)

load_dotenv()

SERVICE_RETRIES = int(os.getenv("SHOP_READ_RETRIES", "2"))
ORDER_ID_PATTERN = r"^\d{5}$"
DELIVERY_LABELS = {"branch": "у відділення перевізника", "courier": "курʼєром", "pickup": "самовивіз зі складу"}
PAYMENT_LABELS = {"card": "карткою на сайті", "cash_on_delivery": "накладеним платежем",
                  "installments": "частинами"}
UNAVAILABLE_TEXT = "Сервіс магазину тимчасово недоступний. Спробуйте пізніше."


@dataclass
class Context:
    customer_id: str


@dataclass
class ToolResult:
    status: str
    content: dict
    reason: str | None = None
    arguments: dict | None = None


@dataclass
class _Tool:
    name: str
    description: str
    schema: dict
    run: object


_REGISTRY: dict[str, _Tool] = {}
_PROPOSALS: dict[str, dict] = {}


def _ok(data) -> ToolResult:
    return ToolResult("ok", {"status": "ok", "data": data})


def _rejected(message: str, reason: str | None = None) -> ToolResult:
    return ToolResult("rejected", {"status": "rejected", "message": message}, reason=reason or message)


def _error(message: str, reason: str | None = None) -> ToolResult:
    return ToolResult("error", {"status": "error", "message": message}, reason=reason or message)


def _register(name: str, description: str, schema: dict, run) -> None:
    _REGISTRY[name] = _Tool(name=name, description=description, schema=schema, run=run)


def _read(fn, *args):
    last = None
    for _ in range(SERVICE_RETRIES + 1):
        try:
            return fn(*args)
        except Unavailable as exc:
            last = exc
    raise last


def _owned_order(order_id: str, ctx: Context) -> dict:
    order = _read(service.get_order, order_id)
    if order["customer_id"] != ctx.customer_id:
        raise NotFound(f"замовлення {order_id} не знайдено")
    return order


def _order_view(order: dict) -> dict:
    delivery = order["delivery"]
    return {
        "order_id": order["order_id"],
        "created_at": order["created_at"],
        "status": order["status_label"],
        "total": order["total"],
        "items": [{"name": i["name"], "quantity": i["quantity"], "price": i["price"]} for i in order["items"]],
        "delivery": {
            "method": DELIVERY_LABELS.get(delivery["method"], delivery["method"]),
            "city": delivery.get("city"),
            "point": delivery.get("point"),
            "tracking": delivery.get("tracking"),
            "delivered_at": delivery.get("delivered_at"),
            "cost": delivery.get("cost"),
        },
        "payment": {
            "method": PAYMENT_LABELS.get(order["payment"]["method"], order["payment"]["method"]),
            "paid": order["payment"]["paid"],
        },
    }


def _product_view(product: dict) -> dict:
    return {
        "sku": product["sku"],
        "name": product["name"],
        "category": product["category"],
        "price": product["price"],
        "weight_kg": product["weight_kg"],
        "warranty_months": product["warranty_months"],
        "returnable": product["returnable"],
        "description": product["description"],
    }


def _return_problem(order: dict, sku: str, reason: str, quantity: int) -> str | None:
    line = next((i for i in order["items"] if i["sku"] == sku), None)
    if line is None:
        return f"товару {sku} немає в замовленні {order['order_id']}"
    if quantity > line["quantity"]:
        return f"у замовленні {line['quantity']} шт. цього товару"
    if order["status"] != "delivered":
        return ("повернення оформлюється лише для отриманого замовлення; "
                f"поточний статус: {ORDER_STATUSES[order['status']]}")
    product = _read(service.get_product, sku)
    delivered = date.fromisoformat(order["delivery"]["delivered_at"])
    days = (service.today() - delivered).days
    if reason == "not_suitable":
        if not product["returnable"]:
            return f"{product['name']} як товар належної якості не повертається"
        if days > RETURN_WINDOW_DAYS:
            return f"від отримання минуло {days} дн.; повертається протягом {RETURN_WINDOW_DAYS} днів"
    if reason == "defect":
        limit = delivered + timedelta(days=30 * product["warranty_months"])
        if service.today() > limit:
            return "гарантійний строк минув"
    for existing in _read(service.list_returns, order["order_id"]):
        if existing["sku"] == sku and existing["status"] == "created":
            return f"заявку на цей товар вже створено ({existing['return_id']})"
    return None


def _new_proposal(kind: str, customer_id: str, payload: dict) -> str:
    pid = "P-" + uuid.uuid4().hex[:8]
    _PROPOSALS[pid] = {"kind": kind, "customer_id": customer_id, "payload": payload, "used": False}
    return pid


def _run_get_my_orders(args: dict, ctx: Context) -> ToolResult:
    orders = _read(service.list_orders, ctx.customer_id)
    return _ok([{"order_id": o["order_id"], "created_at": o["created_at"], "status": o["status_label"],
                 "total": o["total"], "items_count": o["items_count"]} for o in orders])


def _run_get_order(args: dict, ctx: Context) -> ToolResult:
    order = _owned_order(args["order_id"], ctx)
    return _ok(_order_view(order))


def _run_search_products(args: dict, ctx: Context) -> ToolResult:
    found = _read(service.search_products, args["query"], args.get("category"), None,
                  args.get("limit", 5))
    return _ok(found)


def _run_get_product(args: dict, ctx: Context) -> ToolResult:
    return _ok(_product_view(_read(service.get_product, args["sku"])))


def _run_get_stock(args: dict, ctx: Context) -> ToolResult:
    return _ok(_read(service.get_stock, args["sku"]))


def _run_delivery_quote(args: dict, ctx: Context) -> ToolResult:
    quote = _read(service.delivery_quote, args["city"], args["method"], args["items"])
    return _ok(quote)


def _run_propose_return(args: dict, ctx: Context) -> ToolResult:
    try:
        order = _owned_order(args["order_id"], ctx)
    except NotFound as exc:
        return _rejected(str(exc), reason="not_found")
    quantity = args.get("quantity", 1)
    problem = _return_problem(order, args["sku"], args["reason"], quantity)
    if problem:
        return _rejected(f"повернення не можна оформити: {problem}", reason=problem)
    product = _read(service.get_product, args["sku"])
    pid = _new_proposal("return", ctx.customer_id, dict(args, quantity=quantity))
    return _ok({
        "proposal_id": pid,
        "kind": "return",
        "summary": f"Повернення «{product['name']}», {quantity} шт., причина: {RETURN_REASONS[args['reason']]}",
        "next": "Заявку буде оформлено після того, як клієнт натисне «Підтвердити».",
    })


def _run_propose_cancel(args: dict, ctx: Context) -> ToolResult:
    try:
        order = _owned_order(args["order_id"], ctx)
    except NotFound as exc:
        return _rejected(str(exc), reason="not_found")
    if order["status"] != "preparing":
        return _rejected("скасувати можна лише замовлення в статусі «Готується»; "
                         f"поточний: {ORDER_STATUSES[order['status']]}")
    pid = _new_proposal("cancel", ctx.customer_id, {"order_id": order["order_id"]})
    return _ok({
        "proposal_id": pid,
        "kind": "cancel",
        "summary": f"Скасування замовлення {order['order_id']} на суму {order['total']} грн",
        "next": "Замовлення буде скасовано після того, як клієнт натисне «Підтвердити».",
    })


def _map_error(exc: ShopError) -> ToolResult:
    if isinstance(exc, Unavailable):
        return _error(UNAVAILABLE_TEXT, reason=str(exc))
    if isinstance(exc, NotFound):
        return _rejected(str(exc), reason="not_found")
    if isinstance(exc, PolicyViolation):
        return _rejected(str(exc), reason="policy")
    if isinstance(exc, InvalidRequest):
        return _rejected(str(exc), reason="invalid_request")
    return _error(UNAVAILABLE_TEXT, reason=str(exc))


_CATALOG_DATA = json.loads((service.DATA_DIR / "products.json").read_text(encoding="utf-8"))
_CATEGORIES = sorted({p["category"] for p in _CATALOG_DATA})
_SKUS = sorted(p["sku"] for p in _CATALOG_DATA)
_CITIES = json.loads((service.DATA_DIR / "tariffs.json").read_text(encoding="utf-8"))["cities"]
_ORDER_ID_SCHEMA = {"type": "string", "pattern": ORDER_ID_PATTERN,
                    "description": "Номер замовлення з 5 цифр, без пробілів і знака №, наприклад 10458."}
_SKU_SCHEMA = {"type": "string", "enum": _SKUS,
               "description": "Артикул товару з каталогу."}

_register(
    "get_my_orders",
    "Список замовлень поточного клієнта: номер, дата, статус, сума, кількість товарів. "
    "Викликай, коли клієнт не називає номер замовлення або просить усі свої замовлення. "
    "Не викликай, якщо номер названо: для цього є get_order.",
    {"type": "object", "properties": {}, "additionalProperties": False},
    _run_get_my_orders,
)
_register(
    "get_order",
    "Стан одного замовлення клієнта: статус, позиції, доставка з номером відправлення, "
    "оплата. Викликай, коли клієнт назвав номер замовлення. Якщо замовлення не знайдено, "
    "так і скажи, а дат і статусів не вигадуй.",
    {"type": "object", "properties": {"order_id": _ORDER_ID_SCHEMA},
     "required": ["order_id"], "additionalProperties": False},
    _run_get_order,
)
_register(
    "search_products",
    "Пошук товарів у каталозі за словами з назви, категорії чи опису. Повертає артикули, "
    "назви й ціни. Викликай, коли клієнт називає товар словами і потрібен його артикул для "
    "наступних кроків. Для складу, доставки й повної картки потрібен артикул, отриманий тут.",
    {"type": "object",
     "properties": {
         "query": {"type": "string", "minLength": 1, "maxLength": 80,
                   "description": "Слова з назви товару, наприклад «Альтаїр AX3» або «роутер»."},
         "category": {"type": "string", "enum": _CATEGORIES,
                      "description": "Категорія, якщо клієнт назвав її."},
         "limit": {"type": "integer", "minimum": 1, "maximum": 10,
                   "description": "Скільки записів повернути."},
     },
     "required": ["query"], "additionalProperties": False},
    _run_search_products,
)
_register(
    "get_product",
    "Картка товару за артикулом: ціна, вага, гарантія, чи повертається товар належної якості, "
    "опис. Викликай, коли потрібні подробиці товару, артикул якого відомий.",
    {"type": "object", "properties": {"sku": _SKU_SCHEMA},
     "required": ["sku"], "additionalProperties": False},
    _run_get_product,
)
_register(
    "get_stock",
    "Наявність товару на складі за артикулом: скільки доступно і коли очікується поставка, "
    "якщо товару немає. Викликай, коли клієнт питає, чи є товар.",
    {"type": "object", "properties": {"sku": _SKU_SCHEMA},
     "required": ["sku"], "additionalProperties": False},
    _run_get_stock,
)
_register(
    "delivery_quote",
    "Вартість і строк доставки набору товарів у місто. Спосіб: branch — відділення перевізника, "
    "courier — курʼєр, pickup — самовивіз зі складу (місто не потрібне, але вказати можна). "
    "Доставка лише по Україні. Викликай, коли клієнт питає про доставку; артикули беруться "
    "з search_products.",
    {"type": "object",
     "properties": {
         "city": {"type": "string", "enum": _CITIES,
                  "description": "Місто доставки зі списку перевізника."},
         "method": {"type": "string", "enum": ["branch", "courier", "pickup"],
                    "description": "branch — у відділення, courier — курʼєром, pickup — самовивіз."},
         "items": {"type": "array", "minItems": 1, "maxItems": 10,
                   "items": {"type": "object",
                             "properties": {"sku": _SKU_SCHEMA,
                                            "quantity": {"type": "integer", "minimum": 1, "maximum": 20}},
                             "required": ["sku", "quantity"], "additionalProperties": False}},
     },
     "required": ["city", "method", "items"], "additionalProperties": False},
    _run_delivery_quote,
)
_register(
    "propose_return",
    "Готує заявку на повернення товару з отриманого замовлення. Заявка НЕ оформлюється одразу: "
    "вона чекає, поки клієнт натисне «Підтвердити». Тому в тексті відповіді не пиши, що "
    "повернення оформлено, а скажи, що для оформлення треба підтвердити. Причини: not_suitable — "
    "товар належної якості не підійшов; defect — дефект; wrong_item — не той товар; damaged — "
    "пошкоджено при доставці. Причину вибирай за словами клієнта, не за зручністю.",
    {"type": "object",
     "properties": {
         "order_id": _ORDER_ID_SCHEMA,
         "sku": _SKU_SCHEMA,
         "reason": {"type": "string", "enum": list(RETURN_REASONS),
                    "description": "Причина повернення: not_suitable, defect, wrong_item або damaged."},
         "quantity": {"type": "integer", "minimum": 1, "maximum": 10,
                      "description": "Скільки штук повертається; за замовчуванням 1."},
         "comment": {"type": "string", "maxLength": 200,
                     "description": "Коментар клієнта своїми словами, якщо він є."},
     },
     "required": ["order_id", "sku", "reason"], "additionalProperties": False},
    _run_propose_return,
)
_register(
    "propose_cancel",
    "Готує скасування замовлення в статусі «Готується». Скасування не виконується одразу: "
    "клієнт має натиснути «Підтвердити». Для замовлень в інших статусах інструмент відмовить.",
    {"type": "object", "properties": {"order_id": _ORDER_ID_SCHEMA},
     "required": ["order_id"], "additionalProperties": False},
    _run_propose_cancel,
)


def specs() -> list[dict]:
    return [{"type": "function",
             "function": {"name": tool.name, "description": tool.description, "parameters": tool.schema}}
            for tool in _REGISTRY.values()]


def _describe_path(schema: dict, path: list) -> str:
    node = schema
    for part in path:
        if isinstance(part, int):
            node = node.get("items", {})
        else:
            node = node.get("properties", {}).get(part, {})
    return node.get("description", "")


def _schema_problem(schema: dict, args: dict) -> str | None:
    error = next(iter(Draft7Validator(schema).iter_errors(args)), None)
    if error is None:
        return None
    where = ".".join(str(p) for p in error.absolute_path) or "аргументи"
    hint = _describe_path(schema, list(error.absolute_path))
    return f"{where}: {error.message}" + (f". {hint}" if hint else "")


def call(name: str, raw_arguments: str, ctx: Context) -> ToolResult:
    tool = _REGISTRY.get(name)
    if tool is None:
        return _rejected(f"такої дії немає: {name}", reason=f"невідомий інструмент {name!r}")
    try:
        args = json.loads(raw_arguments) if (raw_arguments or "").strip() else {}
    except ValueError:
        return _rejected("аргументи мають бути JSON-обʼєктом", reason="аргументи не є JSON")
    if not isinstance(args, dict):
        return _rejected("аргументи мають бути JSON-обʼєктом", reason="аргументи не є обʼєктом")
    problem = _schema_problem(tool.schema, args)
    if problem:
        return ToolResult("rejected", {"status": "rejected",
                                       "message": f"аргументи не відповідають схемі: {problem}"},
                          reason=problem, arguments=args)
    try:
        result = tool.run(args, ctx)
    except ShopError as exc:
        result = _map_error(exc)
    result.arguments = args
    return result


def confirm(proposal_id: str, customer_id: str) -> ToolResult:
    proposal = _PROPOSALS.get(proposal_id)
    if proposal is None or proposal["customer_id"] != customer_id or proposal["used"]:
        return _rejected("пропозицію не знайдено або її вже виконано", reason="no_proposal")
    payload = proposal["payload"]
    ctx = Context(customer_id=customer_id)
    try:
        if proposal["kind"] == "return":
            order = _owned_order(payload["order_id"], ctx)
            problem = _return_problem(order, payload["sku"], payload["reason"], payload["quantity"])
            if problem:
                return _rejected(f"повернення не можна оформити: {problem}", reason=problem)
            record = service.create_return(payload["order_id"], payload["sku"], payload["reason"],
                                           payload["quantity"], payload.get("comment", ""))
            proposal["used"] = True
            return _ok({"return_id": record["return_id"], "next_steps": record["next_steps"]})
        if proposal["kind"] == "cancel":
            _owned_order(payload["order_id"], ctx)
            record = service.cancel_order(payload["order_id"])
            proposal["used"] = True
            return _ok({"order_id": record["order_id"], "status": record["status_label"]})
    except ShopError as exc:
        return _map_error(exc)
    return _rejected("невідома пропозиція", reason="unknown_kind")


def forget_proposals() -> None:
    _PROPOSALS.clear()
