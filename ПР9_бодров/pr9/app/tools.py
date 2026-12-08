import json
from dataclasses import dataclass
from datetime import date

import jsonschema

from shop import service

REASONS = ("not_suitable", "defect", "wrong_item", "damaged")
DELIVERY_FIELDS = ("method", "carrier", "city", "point", "tracking", "delivered_at", "cost")
ITEM_FIELDS = ("sku", "name", "quantity", "price")
ORDER_FIELDS = ("order_id", "created_at", "status", "status_label", "total")
PRODUCT_FIELDS = ("sku", "name", "category", "price", "weight_kg", "warranty_months", "returnable", "bulky")
RETURN_FIELDS = ("return_id", "order_id", "sku", "quantity", "reason", "created_at", "status", "next_steps")
MAX_LINES = 20


@dataclass
class Context:
    customer_id: str


@dataclass
class ToolResult:
    status: str
    content: dict | list | str | None = None
    reason: str | None = None
    arguments: dict | None = None


class Rejected(Exception):
    pass


def _obj(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


ORDER_ID = {"type": "string", "minLength": 1, "maxLength": 20}
SKU = {"type": "string", "minLength": 1, "maxLength": 30}


def _days_since(value):
    if not value:
        return None
    return (service.today() - date.fromisoformat(value)).days


def _own_order(order_id, ctx):
    try:
        order = service.get_order(str(order_id))
    except service.NotFound:
        order = None
    if order is None or order["customer_id"] != ctx.customer_id:
        raise Rejected(f"замовлення {order_id} серед ваших не знайдено")
    return order


def _order_view(order):
    delivery = order["delivery"]
    view = {key: order[key] for key in ORDER_FIELDS if key in order}
    view["items"] = [{key: item[key] for key in ITEM_FIELDS} for item in order["items"]]
    view["delivery"] = {key: delivery.get(key) for key in DELIVERY_FIELDS}
    view["payment"] = {"method": order["payment"]["method"], "paid": order["payment"]["paid"]}
    view["days_since_delivery"] = _days_since(delivery.get("delivered_at"))
    return view


def _return_view(record):
    return {key: record[key] for key in RETURN_FIELDS}


def _list_my_orders(args, ctx):
    return service.list_orders(ctx.customer_id)


def _get_my_order(args, ctx):
    return _order_view(_own_order(args["order_id"], ctx))


def _list_my_returns(args, ctx):
    _own_order(args["order_id"], ctx)
    return [_return_view(r) for r in service.list_returns(str(args["order_id"]))]


def _get_product(args, ctx):
    product = service.get_product(args["sku"])
    return {key: product[key] for key in PRODUCT_FIELDS}


def _get_stock(args, ctx):
    return service.get_stock(args["sku"])


def _search_products(args, ctx):
    return service.search_products(args.get("query", ""), args.get("category"),
                                   args.get("max_price"), args.get("limit", 10))


def _delivery_quote(args, ctx):
    city = service.get_customer(ctx.customer_id)["city"]
    return service.delivery_quote(city, args["method"], args["items"])


def _create_return(args, ctx):
    order = _own_order(args["order_id"], ctx)
    record = service.create_return(order["order_id"], args["sku"], args["reason"],
                                   args.get("quantity", 1), args.get("comment", ""))
    return _return_view(record)


def _cancel_order(args, ctx):
    order = _own_order(args["order_id"], ctx)
    cancelled = service.cancel_order(order["order_id"])
    return {"order_id": cancelled["order_id"], "status": cancelled["status"],
            "status_label": cancelled["status_label"]}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    run: object


TOOLS = [
    Tool("list_my_orders",
         "Замовлення цього клієнта: номер, дата, статус, сума. Щоб знайти замовлення за товаром, "
         "спершу подивись цей список.",
         _obj({}), _list_my_orders),
    Tool("get_my_order",
         "Одне замовлення клієнта: статус, позиції з артикулами, доставка з номером відправлення, "
         "дата отримання. Чужі замовлення не знаходяться.",
         _obj({"order_id": ORDER_ID}, ["order_id"]), _get_my_order),
    Tool("list_my_returns",
         "Заявки на повернення за замовленням клієнта. Перевіряй їх перед створенням нової заявки.",
         _obj({"order_id": ORDER_ID}, ["order_id"]), _list_my_returns),
    Tool("get_product",
         "Картка товару: ціна, гарантія, чи повертається товар належної якості, вага, габарити.",
         _obj({"sku": SKU}, ["sku"]), _get_product),
    Tool("get_stock",
         "Наявність товару на складі й очікувана дата поставки.",
         _obj({"sku": SKU}, ["sku"]), _get_stock),
    Tool("search_products",
         "Пошук товарів у каталозі за словами. Повертає артикули, назви, категорії та ціни.",
         _obj({"query": {"type": "string", "maxLength": 100},
               "category": {"type": "string", "maxLength": 50},
               "max_price": {"type": "number", "minimum": 0},
               "limit": {"type": "integer", "minimum": 1, "maximum": 10}}, ["query"]),
         _search_products),
    Tool("delivery_quote",
         "Вартість і строк доставки товарів у місто клієнта. method: branch, courier або pickup.",
         _obj({"method": {"type": "string", "enum": ["branch", "courier", "pickup"]},
               "items": {"type": "array", "minItems": 1, "maxItems": MAX_LINES,
                         "items": _obj({"sku": SKU,
                                        "quantity": {"type": "integer", "minimum": 1, "maximum": 20}},
                                       ["sku", "quantity"])}},
              ["method", "items"]),
         _delivery_quote),
    Tool("create_return",
         "Створити заявку на повернення товару з замовлення клієнта. Сервіс перевіряє правила магазину. "
         "reason: not_suitable, defect, wrong_item або damaged.",
         _obj({"order_id": ORDER_ID, "sku": SKU,
               "reason": {"type": "string", "enum": list(REASONS)},
               "quantity": {"type": "integer", "minimum": 1, "maximum": 20},
               "comment": {"type": "string", "maxLength": 300}},
              ["order_id", "sku", "reason"]),
         _create_return),
    Tool("cancel_order",
         "Скасувати замовлення клієнта. Можливо лише в статусі «Готується».",
         _obj({"order_id": ORDER_ID}, ["order_id"]), _cancel_order),
]

REGISTRY = {tool.name: tool for tool in TOOLS}


def specs(names=None):
    return [{"type": "function",
             "function": {"name": tool.name, "description": tool.description,
                          "parameters": tool.parameters}}
            for tool in TOOLS if names is None or tool.name in names]


def call(name, raw_arguments, ctx):
    tool = REGISTRY.get(name)
    if tool is None:
        return ToolResult("rejected", reason=f"інструмента {name!r} немає")
    try:
        args = json.loads(raw_arguments) if isinstance(raw_arguments, str) else dict(raw_arguments or {})
    except (TypeError, ValueError):
        return ToolResult("rejected", reason="аргументи не є JSON")
    if not isinstance(args, dict):
        return ToolResult("rejected", reason="аргументи мають бути об'єктом")
    try:
        jsonschema.validate(args, tool.parameters)
    except jsonschema.ValidationError as exc:
        return ToolResult("rejected", reason=f"некоректні аргументи: {exc.message}", arguments=args)
    try:
        content = tool.run(args, ctx)
    except Rejected as exc:
        return ToolResult("rejected", reason=str(exc), arguments=args)
    except service.Unavailable as exc:
        return ToolResult("error", reason=str(exc), arguments=args)
    except service.ShopError as exc:
        return ToolResult("rejected", reason=str(exc), arguments=args)
    except Exception as exc:
        return ToolResult("error", reason=f"внутрішня помилка: {type(exc).__name__}", arguments=args)
    return ToolResult("ok", content=content, arguments=args)
