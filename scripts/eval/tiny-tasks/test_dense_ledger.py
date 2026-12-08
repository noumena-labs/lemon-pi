"""Tests for dense_ledger.py. Seed file for scripts/tiny-tasks.mjs (dense-edit task)."""

import unittest
from datetime import date

import dense_ledger as dl


class DenseLedgerTests(unittest.TestCase):
    def _seeded(self):
        led = dl.build_standard_ledger("USD")
        led.post(date(2026, 1, 1), "Initial capital", [
            dl.PostingLine("1000", debit=5000.00),
            dl.PostingLine("3000", credit=5000.00),
        ])
        led.post(date(2026, 1, 10), "Product sale", [
            dl.PostingLine("1000", debit=1200.00),
            dl.PostingLine("4000", credit=1200.00),
        ])
        led.post(date(2026, 1, 15), "Operating costs", [
            dl.PostingLine("5100", debit=450.00),
            dl.PostingLine("1000", credit=450.00),
        ])
        return led

    def test_revenue_normal_balance_and_income_statement(self):
        led = self._seeded()
        self.assertEqual(led.account_balance("4000"), 1200.00)
        self.assertEqual(led.account_balance("5100"), 450.00)
        inc = led.income_statement(date(2026, 1, 1), date(2026, 1, 31))
        self.assertEqual(inc, {"revenue": 1200.00, "expense": 450.00, "net_income": 750.00})
        dr, cr = led.trial_balance_totals()
        self.assertEqual(dr, cr)
        self.assertEqual(dr, 6200.00)

    def test_foreign_currency_conversion_to_base(self):
        led = dl.build_standard_ledger("USD")
        led.fx.set_rate("EUR", 1.10)  # 1 EUR = 1.10 USD
        led.add_account("1010", "Euro Cash", "asset", currency="EUR")
        led.post(date(2026, 2, 1), "EUR consulting invoice paid", [
            dl.PostingLine("1010", debit=100.00, currency="EUR"),
            dl.PostingLine("4100", credit=110.00, currency="USD"),
        ])
        self.assertEqual(led.account_balance("1010"), 110.00)
        self.assertEqual(led.account_balance("4100"), 110.00)
        self.assertEqual(led.fx.to_base(200.00, "EUR"), 220.00)

    def test_period_close_transfers_net_income_to_retained_earnings(self):
        led = self._seeded()
        closing = led.close_period(date(2026, 1, 31), "3100")
        self.assertIsNotNone(closing)
        self.assertEqual(led.account_balance("4000"), 0.00)
        self.assertEqual(led.account_balance("5100"), 0.00)
        self.assertEqual(led.account_balance("3100"), 750.00)
        bs = led.balance_sheet(date(2026, 1, 31))
        self.assertEqual(bs["assets"], 5750.00)
        self.assertEqual(bs["assets"], bs["liabilities"] + bs["equity"])
        with self.assertRaises(dl.LedgerError):
            led.post(date(2026, 1, 20), "Backdated entry", [
                dl.PostingLine("5100", debit=10.00),
                dl.PostingLine("1000", credit=10.00),
            ])

    def test_aging_report_and_csv_export(self):
        led = dl.build_standard_ledger("USD")
        led.post(date(2026, 1, 1), "Invoice 1", [
            dl.PostingLine("1100", debit=300.00, party="Acme"),
            dl.PostingLine("4000", credit=300.00),
        ], due_on=date(2026, 1, 15))
        led.post(date(2026, 2, 10), "Invoice 2", [
            dl.PostingLine("1100", debit=500.00, party="Acme"),
            dl.PostingLine("4000", credit=500.00),
        ], due_on=date(2026, 3, 1))
        aging = led.aging_report("1100", date(2026, 3, 10))
        self.assertEqual(aging["Acme"]["31-60"], 300.00)
        self.assertEqual(aging["Acme"]["current"], 500.00)
        self.assertIn("JE-00001", led.export_journal_csv())


if __name__ == "__main__":
    unittest.main()
