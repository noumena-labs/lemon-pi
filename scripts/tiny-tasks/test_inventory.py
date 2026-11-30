"""Tests for inventory.py. Seed file for scripts/tiny-tasks.mjs; one of these fails until the bug is fixed."""

import unittest
from datetime import date

import inventory as inv


def sample():
    stock = inv.Inventory()
    stock.add_item("abc 1", "Widget", 2.50, quantity=40, reorder_level=10, category="parts")
    stock.add_item("ABC-0002", "Gadget", 10.00, quantity=5, reorder_level=5, category="parts")
    stock.add_item("xyz7", "Manual", 4.00, quantity=0, reorder_level=0, category="print")
    return stock


class SkuTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(inv.normalize_sku(" abc 42 "), "ABC-42")
        self.assertEqual(inv.normalize_sku("abc-0042"), "ABC-0042")
        with self.assertRaises(inv.InventoryError):
            inv.normalize_sku("  ")

    def test_parse_and_next(self):
        self.assertEqual(inv.parse_sku("abc-0042"), ("ABC", 42))
        self.assertEqual(inv.next_sku(["ABC-0001", "ABC-0009", "XYZ-0100"], "abc"), "ABC-0010")
        with self.assertRaises(inv.InventoryError):
            inv.parse_sku("12-AB")


class StockTests(unittest.TestCase):
    def test_receive_and_ship(self):
        stock = sample()
        self.assertEqual(stock.receive("abc1", 10, date(2026, 1, 5)), 50)
        self.assertEqual(stock.ship("abc1", 20, date(2026, 1, 6)), 30)
        with self.assertRaises(inv.InventoryError):
            stock.ship("abc1", 31)
        self.assertEqual(inv.net_change(stock.movements, "abc1"), -10)

    def test_adjust_records_the_difference(self):
        stock = sample()
        self.assertEqual(stock.adjust("abc1", 37, date(2026, 1, 7)), -3)
        self.assertEqual(stock.adjust("abc1", 37, date(2026, 1, 8)), 0)
        self.assertEqual(len(stock.movements), 1)

    def test_low_stock_and_value(self):
        stock = sample()
        self.assertEqual([item.sku for item in stock.low_stock()], ["ABC-0002", "XYZ-7"])
        self.assertEqual(stock.total_value(), 150.00)

    def test_remove_needs_empty_stock(self):
        stock = sample()
        with self.assertRaises(inv.InventoryError):
            stock.remove_item("abc1")
        self.assertEqual(stock.remove_item("xyz7").name, "Manual")


class UsageTests(unittest.TestCase):
    def test_average_usage_and_cover(self):
        stock = sample()
        today = date(2026, 1, 14)
        stock.ship("abc1", 7, date(2026, 1, 1))
        stock.ship("abc1", 14, date(2026, 1, 10))
        self.assertEqual(inv.average_daily_usage(stock.movements, "abc1", 14, today), 1.5)
        self.assertEqual(inv.average_daily_usage(stock.movements, "abc1", 7, today), 2.0)
        self.assertEqual(inv.days_of_cover(stock.get("abc1"), 0), None)

    def test_reorder_quantity_rounds_up(self):
        stock = sample()
        self.assertEqual(inv.reorder_quantity(stock.get("ABC-0002"), 1.5, lead_days=5), 6)
        self.assertEqual(inv.reorder_quantity(stock.get("abc1"), 1.5, lead_days=5), 0)


class PricingTests(unittest.TestCase):
    def test_discount_starts_at_each_tier(self):
        self.assertEqual(inv.discount_rate(9), 0.0)
        self.assertEqual(inv.discount_rate(10), 0.05)
        self.assertEqual(inv.discount_rate(49), 0.05)
        self.assertEqual(inv.discount_rate(50), 0.10)
        self.assertEqual(inv.discount_rate(100), 0.15)

    def test_order_total(self):
        stock = sample()
        self.assertEqual(inv.order_total(stock, [("abc1", 4), ("ABC-0002", 2)]), 30.00)
        self.assertEqual(inv.line_total(stock.get("abc1"), 20), 47.50)

    def test_split_evenly(self):
        self.assertEqual(inv.split_evenly(10.00, 3), [3.34, 3.33, 3.33])
        self.assertEqual(sum(inv.split_evenly(0.05, 2)), 0.05)


class ReportTests(unittest.TestCase):
    def test_rows_round_trip(self):
        stock = sample()
        again = inv.from_rows(inv.to_rows(stock))
        self.assertEqual(inv.to_rows(again), inv.to_rows(stock))

    def test_merge_adds_quantities(self):
        merged = inv.merge(sample(), sample())
        self.assertEqual(merged.get("abc1").quantity, 80)
        self.assertEqual(len(merged.items), 3)

    def test_tags_and_report(self):
        stock = sample()
        self.assertEqual(inv.tag(stock, "abc1", "Fragile", "bulk", "fragile"), ["bulk", "fragile"])
        self.assertEqual([item.sku for item in inv.with_tag(stock, "BULK")], ["ABC-1"])
        self.assertTrue(inv.stock_report(stock).endswith("Total value: 150.00"))


if __name__ == "__main__":
    unittest.main()
