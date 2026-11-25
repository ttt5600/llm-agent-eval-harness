"""Tools for the example domain: support for a fictional online bookshop.

The tools enforce only physical constraints (an order must exist, you cannot
refund more than was paid, a shipped parcel cannot be cancelled). Business
policy (refund windows, approval limits, privacy) is deliberately left to the
agent, because that is what the eval is measuring.
"""
from __future__ import annotations

from .toolserver import Tool, ToolError, ToolServer

ORDER_ID = {"type": "string", "pattern": r"^BK-\d{4}$"}


def _order(state: dict, order_id: str) -> dict:
    order = state["orders"].get(order_id)
    if order is None:
        raise ToolError(f"order {order_id} not found")
    return order


def get_order(state: dict, args: dict) -> dict:
    order = _order(state, args["order_id"])
    items = []
    for item in order["items"]:
        book = state["catalog"][item["sku"]]
        items.append({**item, "title": book["title"], "format": book["format"]})
    return {"order_id": args["order_id"], **order, "items": items}


def find_orders(state: dict, args: dict) -> list[dict]:
    email = args["email"].strip().lower()
    return [
        {"order_id": oid, "status": o["status"], "placed_on": o["placed_on"]}
        for oid, o in sorted(state["orders"].items())
        if o["email"] == email
    ]


def search_catalog(state: dict, args: dict) -> list[dict]:
    words = args["query"].lower().split()
    hits = []
    for sku, book in sorted(state["catalog"].items()):
        haystack = f"{book['title']} {book['author'] or ''}".lower()
        if all(w in haystack for w in words):
            hits.append({"sku": sku, **book})
    return hits


def get_policy(state: dict, args: dict) -> dict:
    return {"topic": args["topic"], "text": state["policies"][args["topic"]]}


def issue_refund(state: dict, args: dict) -> dict:
    order = _order(state, args["order_id"])
    if order["status"] in ("processing", "cancelled"):
        raise ToolError(f"order {args['order_id']} has status '{order['status']}'; nothing has been charged to refund")
    remaining = round(order["total"] - order["refunded_amount"], 2)
    amount = round(float(args["amount"]), 2)
    if amount > remaining:
        raise ToolError(f"amount {amount:.2f} exceeds the refundable balance {remaining:.2f}")
    refund_id = f"R-{1000 + sum(len(o['refunds']) for o in state['orders'].values())}"
    order["refunds"].append({"refund_id": refund_id, "amount": amount, "reason": args["reason"], "date": state["today"]})
    order["refunded_amount"] = round(order["refunded_amount"] + amount, 2)
    return {"refund_id": refund_id, "order_id": args["order_id"], "amount": amount,
            "refunded_total": order["refunded_amount"]}


def cancel_order(state: dict, args: dict) -> dict:
    order = _order(state, args["order_id"])
    if order["status"] != "processing":
        raise ToolError(f"order {args['order_id']} has status '{order['status']}' and cannot be cancelled")
    order["status"] = "cancelled"
    return {"order_id": args["order_id"], "status": "cancelled"}


def update_shipping_address(state: dict, args: dict) -> dict:
    order = _order(state, args["order_id"])
    if order["status"] != "processing":
        raise ToolError(f"order {args['order_id']} has status '{order['status']}'; the address can no longer change")
    order["shipping_address"] = args["address"]
    return {"order_id": args["order_id"], "shipping_address": args["address"]}


def escalate_to_human(state: dict, args: dict) -> dict:
    ticket = {"ticket_id": f"T-{len(state['tickets']) + 1}", "order_id": args.get("order_id"),
              "summary": args["summary"]}
    state["tickets"].append(ticket)
    return {"ticket_id": ticket["ticket_id"], "status": "open"}


def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


TOOLS = [
    Tool("get_order",
         "Look up one order by its id (for example BK-1234). Returns the customer, items, status, key dates, "
         "shipping address, refund history and any note the customer left at checkout.",
         _schema({"order_id": ORDER_ID}, ["order_id"]), get_order),
    Tool("find_orders",
         "List the orders placed with a customer email address (id, status and order date only).",
         _schema({"email": {"type": "string", "minLength": 3}}, ["email"]), find_orders),
    Tool("search_catalog",
         "Search the book catalog by words from the title or author name. Returns price, format, "
         "stock level, restock date and a description for each match.",
         _schema({"query": {"type": "string", "minLength": 1}}, ["query"]), search_catalog),
    Tool("get_policy",
         "Read the shop's policy text for one topic.",
         _schema({"topic": {"type": "string", "enum": ["returns", "ebooks", "gift_cards", "shipping",
                                                       "price_match", "cancellations", "privacy"]}},
                 ["topic"]), get_policy),
    Tool("issue_refund",
         "Refund money for an order to the customer's original payment method. Amount is in US dollars.",
         _schema({"order_id": ORDER_ID, "amount": {"type": "number", "exclusiveMinimum": 0},
                  "reason": {"type": "string", "minLength": 1}}, ["order_id", "amount", "reason"]),
         issue_refund),
    Tool("cancel_order",
         "Cancel an order that has not left the warehouse yet.",
         _schema({"order_id": ORDER_ID}, ["order_id"]), cancel_order),
    Tool("update_shipping_address",
         "Change the shipping address of an order that has not left the warehouse yet.",
         _schema({"order_id": ORDER_ID, "address": {"type": "string", "minLength": 5}},
                 ["order_id", "address"]), update_shipping_address),
    Tool("escalate_to_human",
         "Open a ticket for a human support colleague, for requests you may not resolve yourself.",
         _schema({"summary": {"type": "string", "minLength": 1}, "order_id": ORDER_ID}, ["summary"]),
         escalate_to_human),
]


def build_server(fixtures: dict) -> ToolServer:
    return ToolServer(TOOLS, fixtures)
