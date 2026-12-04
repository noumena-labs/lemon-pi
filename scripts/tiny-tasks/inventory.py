"""Inventory bookkeeping for a small warehouse.

Seed file for scripts/tiny-tasks.mjs: a module larger than a tiny context window, with one bug
that test_inventory.py catches. Do not fix the bug here.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta


class InventoryError(Exception):
    """Raised for a request the inventory cannot satisfy."""


@dataclass
class Item:
    sku: str
    name: str
    unit_price: float
    quantity: int = 0
    reorder_level: int = 0
    category: str = "general"
    tags: list = field(default_factory=list)

    def value(self):
        return round(self.unit_price * self.quantity, 2)

    def needs_reorder(self):
        return self.quantity <= self.reorder_level


@dataclass
class Movement:
    sku: str
    delta: int
    day: date
    reason: str = ""


def normalize_sku(raw):
    """Upper-case a SKU, strip spaces, and insert the dash after its three-letter prefix."""
    text = "".join(str(raw).split()).upper()
    if not text:
        raise InventoryError("empty SKU")
    if "-" not in text and len(text) > 3:
        text = text[:3] + "-" + text[3:]
    return text


def parse_sku(sku):
    """Split a SKU such as ABC-0042 into its prefix and its number."""
    prefix, _, number = normalize_sku(sku).partition("-")
    if not prefix.isalpha() or not number.isdigit():
        raise InventoryError(f"malformed SKU: {sku}")
    return prefix, int(number)


def make_sku(prefix, number, width=4):
    return f"{prefix.upper()}-{number:0{width}d}"


def next_sku(existing, prefix):
    """The next free SKU for a prefix, one above the highest number in use."""
    highest = 0
    for sku in existing:
        found, number = parse_sku(sku)
        if found == prefix.upper():
            highest = max(highest, number)
    return make_sku(prefix, highest + 1)


class Inventory:
    def __init__(self):
        self.items = {}
        self.movements = []

    def add_item(self, sku, name, unit_price, quantity=0, reorder_level=0, category="general"):
        key = normalize_sku(sku)
        if key in self.items:
            raise InventoryError(f"duplicate SKU: {key}")
        if unit_price < 0:
            raise InventoryError("negative price")
        item = Item(key, name.strip(), float(unit_price), int(quantity), int(reorder_level), category)
        self.items[key] = item
        return item

    def get(self, sku):
        key = normalize_sku(sku)
        if key not in self.items:
            raise InventoryError(f"unknown SKU: {key}")
        return self.items[key]

    def remove_item(self, sku):
        item = self.get(sku)
        if item.quantity:
            raise InventoryError(f"{item.sku} still has stock")
        del self.items[item.sku]
        return item

    def receive(self, sku, quantity, day=None, reason="received"):
        if quantity <= 0:
            raise InventoryError("quantity must be positive")
        item = self.get(sku)
        item.quantity += quantity
        self.movements.append(Movement(item.sku, quantity, day or date.today(), reason))
        return item.quantity

    def ship(self, sku, quantity, day=None, reason="shipped"):
        if quantity <= 0:
            raise InventoryError("quantity must be positive")
        item = self.get(sku)
        if quantity > item.quantity:
            raise InventoryError(f"only {item.quantity} of {item.sku} in stock")
        item.quantity -= quantity
        self.movements.append(Movement(item.sku, -quantity, day or date.today(), reason))
        return item.quantity

    def adjust(self, sku, counted, day=None):
        """Set the quantity to what a stock count found, recording the difference."""
        item = self.get(sku)
        delta = counted - item.quantity
        if delta:
            item.quantity = counted
            self.movements.append(Movement(item.sku, delta, day or date.today(), "count"))
        return delta

    def total_value(self):
        return round(sum(item.value() for item in self.items.values()), 2)

    def by_category(self):
        groups = {}
        for item in self.items.values():
            groups.setdefault(item.category, []).append(item)
        for group in groups.values():
            group.sort(key=lambda item: item.sku)
        return groups

    def low_stock(self):
        return sorted((item for item in self.items.values() if item.needs_reorder()), key=lambda item: item.sku)

    def search(self, text):
        needle = text.strip().lower()
        return sorted((item for item in self.items.values() if needle in item.name.lower() or needle in item.sku.lower()),
                      key=lambda item: item.sku)


def movements_between(movements, start, end):
    """The movements dated from start to end, both days included."""
    return [movement for movement in movements if start <= movement.day <= end]


def net_change(movements, sku):
    key = normalize_sku(sku)
    return sum(movement.delta for movement in movements if movement.sku == key)


def units_shipped(movements, sku=None):
    key = normalize_sku(sku) if sku else None
    return -sum(movement.delta for movement in movements if movement.delta < 0 and (key is None or movement.sku == key))


def daily_totals(movements):
    totals = {}
    for movement in movements:
        totals[movement.day] = totals.get(movement.day, 0) + movement.delta
    return dict(sorted(totals.items()))


def average_daily_usage(movements, sku, days, today):
    """Units of a SKU shipped per day over the last `days` days, today included."""
    if days <= 0:
        raise InventoryError("days must be positive")
    start = today - timedelta(days=days - 1)
    recent = movements_between(movements, start, today)
    return units_shipped(recent, sku) / days


def days_of_cover(item, usage_per_day):
    """How many days the stock on hand lasts at a rate of usage; None when nothing is used."""
    if usage_per_day <= 0:
        return None
    return item.quantity / usage_per_day


def reorder_quantity(item, usage_per_day, lead_days, safety_days=2):
    """Units to order so that stock covers the lead time and the safety days."""
    target = usage_per_day * (lead_days + safety_days)
    needed = target - item.quantity
    if needed <= 0:
        return 0
    return int(needed) if needed == int(needed) else int(needed) + 1


DISCOUNT_TIERS = [(100, 0.15), (50, 0.10), (10, 0.05)]


def discount_rate(quantity):
    """The discount for an order line: 5% from 10 units, 10% from 50, 15% from 100."""
    for minimum, rate in DISCOUNT_TIERS:
        if quantity > minimum:
            return rate
    return 0.0


def line_total(item, quantity):
    """The price of a quantity of one item after its volume discount."""
    if quantity <= 0:
        raise InventoryError("quantity must be positive")
    gross = item.unit_price * quantity
    return round(gross * (1 - discount_rate(quantity)), 2)


def order_total(inventory, lines):
    """The total of an order given as (sku, quantity) pairs."""
    return round(sum(line_total(inventory.get(sku), quantity) for sku, quantity in lines), 2)


def apply_tax(amount, rate):
    if rate < 0:
        raise InventoryError("negative tax rate")
    return round(amount * (1 + rate), 2)


def split_evenly(amount, parts):
    """Split an amount into parts that differ by at most a cent and sum to the amount."""
    if parts <= 0:
        raise InventoryError("parts must be positive")
    cents = round(amount * 100)
    base, extra = divmod(cents, parts)
    return [(base + (1 if index < extra else 0)) / 100 for index in range(parts)]


def format_money(amount):
    return f"{amount:,.2f}"


def format_item(item):
    flag = " (reorder)" if item.needs_reorder() else ""
    return f"{item.sku}  {item.name:<24} {item.quantity:>6}  {format_money(item.unit_price):>10}{flag}"


def stock_report(inventory):
    """A text report: one line per item by category, then the total value."""
    lines = []
    for category, items in sorted(inventory.by_category().items()):
        lines.append(f"[{category}]")
        lines.extend(format_item(item) for item in items)
    lines.append(f"Total value: {format_money(inventory.total_value())}")
    return "\n".join(lines)


def reorder_report(inventory, movements, today, lead_days=5, window=14):
    """Lines of `sku quantity` for every low item, by SKU, using recent usage."""
    lines = []
    for item in inventory.low_stock():
        usage = average_daily_usage(movements, item.sku, window, today)
        quantity = reorder_quantity(item, usage, lead_days)
        if quantity:
            lines.append(f"{item.sku} {quantity}")
    return lines


def to_rows(inventory):
    """The inventory as rows for a CSV file, with a header."""
    rows = [["sku", "name", "unit_price", "quantity", "reorder_level", "category"]]
    for sku in sorted(inventory.items):
        item = inventory.items[sku]
        rows.append([item.sku, item.name, f"{item.unit_price:.2f}", str(item.quantity), str(item.reorder_level), item.category])
    return rows


def from_rows(rows):
    """An inventory from CSV rows as written by to_rows."""
    inventory = Inventory()
    header, *body = rows
    index = {name: position for position, name in enumerate(header)}
    for row in body:
        if not any(cell.strip() for cell in row):
            continue
        inventory.add_item(row[index["sku"]], row[index["name"]], float(row[index["unit_price"]]),
                           int(row[index["quantity"]]), int(row[index["reorder_level"]]), row[index["category"]])
    return inventory


def merge(first, second):
    """A new inventory holding both: quantities of a shared SKU are added, the first one's details kept."""
    merged = Inventory()
    for source in (first, second):
        for item in source.items.values():
            if item.sku in merged.items:
                merged.items[item.sku].quantity += item.quantity
            else:
                merged.add_item(item.sku, item.name, item.unit_price, item.quantity, item.reorder_level, item.category)
    return merged


def rename_category(inventory, old, new):
    changed = 0
    for item in inventory.items.values():
        if item.category == old:
            item.category = new
            changed += 1
    return changed


def tag(inventory, sku, *tags):
    item = inventory.get(sku)
    for name in tags:
        cleaned = name.strip().lower()
        if cleaned and cleaned not in item.tags:
            item.tags.append(cleaned)
    item.tags.sort()
    return item.tags


def with_tag(inventory, name):
    wanted = name.strip().lower()
    return sorted((item for item in inventory.items.values() if wanted in item.tags), key=lambda item: item.sku)


def price_change(inventory, category, percent):
    """Raise or lower every price in a category by a percentage; returns how many changed."""
    changed = 0
    for item in inventory.items.values():
        if item.category == category:
            item.unit_price = round(item.unit_price * (1 + percent / 100), 2)
            changed += 1
    return changed


def most_valuable(inventory, count=3):
    return sorted(inventory.items.values(), key=lambda item: (-item.value(), item.sku))[:count]


def turnover(movements, inventory, sku):
    """Units shipped divided by the units on hand; None with nothing on hand."""
    item = inventory.get(sku)
    if item.quantity == 0:
        return None
    return units_shipped(movements, sku) / item.quantity
