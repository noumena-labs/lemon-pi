"""Hidden functional verification suite for the py-engine task (scripts/tiny-tasks.mjs)."""

import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.getcwd())
import sheet


class SheetFormulaTests(unittest.TestCase):
    def test_literals_and_case_insensitive_cells(self):
        s = sheet.Sheet()
        s.set("a1", 10)
        s.set("B2", "hello")
        self.assertEqual(s.get("A1"), 10)
        self.assertEqual(s.get("b2"), "hello")
        self.assertIsNone(s.get("C3"))
        self.assertEqual(s.raw("a1"), 10)

    def test_arithmetic_precedence_and_unary_minus(self):
        s = sheet.Sheet()
        s.set("A1", 3)
        s.set("A2", 4)
        s.set("A3", 2)
        s.set("B1", "=A1 + A2 * A3")
        s.set("B2", "=(A1 + A2) * A3")
        s.set("B3", "=-A1 + A2 / A3")
        self.assertEqual(s.get("B1"), 11)
        self.assertEqual(s.get("B2"), 14)
        self.assertTrue(math.isclose(s.get("B3"), -1.0))

    def test_ranges_and_aggregates(self):
        s = sheet.Sheet()
        vals = {"A1": 2, "A2": 4, "B1": 6, "B2": 8, "C1": "note"}
        for k, v in vals.items():
            s.set(k, v)
        s.set("D1", "=SUM(A1:B2)")
        s.set("D2", "=AVG(A1:B2)")
        s.set("D3", "=MIN(A1:B2)")
        s.set("D4", "=MAX(A1:B2)")
        s.set("D5", "=COUNT(A1:C2)")
        self.assertEqual(s.get("D1"), 20)
        self.assertTrue(math.isclose(s.get("D2"), 5.0))
        self.assertEqual(s.get("D3"), 2)
        self.assertEqual(s.get("D4"), 8)
        self.assertEqual(s.get("D5"), 4)

    def test_if_function_and_comparisons(self):
        s = sheet.Sheet()
        s.set("A1", 15)
        s.set("A2", 5)
        s.set("B1", "=IF(A1 > 10, A1 * 2, 0)")
        s.set("B2", "=IF(A2 >= 10, 100, A2 + 1)")
        s.set("B3", "=IF(A1 == 15, 1, 0)")
        self.assertEqual(s.get("B1"), 30)
        self.assertEqual(s.get("B2"), 6)
        self.assertEqual(s.get("B3"), 1)

    def test_transitive_recalculation_and_clear(self):
        s = sheet.Sheet()
        s.set("A1", 5)
        s.set("A2", "=A1 * 2")
        s.set("A3", "=A2 + A1")
        self.assertEqual(s.get("A3"), 15)
        s.set("A1", 10)
        self.assertEqual(s.get("A2"), 20)
        self.assertEqual(s.get("A3"), 30)
        s.clear("A1")
        self.assertIsNone(s.get("A1"))
        self.assertEqual(s.get("A2"), 0)
        self.assertEqual(s.get("A3"), 0)

    def test_cycle_detection_and_atomic_rollback(self):
        s = sheet.Sheet()
        s.set("A1", 10)
        s.set("B1", "=A1 + 5")
        s.set("C1", "=B1 * 2")
        self.assertEqual(s.get("C1"), 30)
        with self.assertRaises(sheet.CycleError):
            s.set("A1", "=C1 + 1")
        # State must remain intact after rejected cycle.
        self.assertEqual(s.get("A1"), 10)
        self.assertEqual(s.get("B1"), 15)
        self.assertEqual(s.get("C1"), 30)
        with self.assertRaises(sheet.CycleError):
            s.set("D1", "=D1 + 1")
        self.assertIsNone(s.get("D1"))

    def test_csv_round_trip_preserves_formulas(self):
        s = sheet.Sheet()
        s.set("A1", 4)
        s.set("B1", 6)
        s.set("C1", "=SUM(A1:B1)")
        s.set("A2", "label")
        exported = s.to_csv()
        reloaded = sheet.Sheet.from_csv(exported)
        self.assertEqual(reloaded.get("C1"), 10)
        self.assertEqual(reloaded.get("A2"), "label")
        reloaded.set("A1", 14)
        self.assertEqual(reloaded.get("C1"), 20)

    def test_cli_set_get_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = str(Path(tmp) / "book.csv")
            for args in [
                ["set", "A1", "7"],
                ["set", "A2", "8"],
                ["set", "A3", "=SUM(A1:A2)"],
            ]:
                r = subprocess.run([sys.executable, "sheet.py", csv_path, *args], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
            got = subprocess.run([sys.executable, "sheet.py", csv_path, "get", "A3"], capture_output=True, text=True)
            self.assertEqual(got.returncode, 0, got.stderr)
            self.assertIn("15", got.stdout)
            dumped = subprocess.run([sys.executable, "sheet.py", csv_path, "dump"], capture_output=True, text=True)
            self.assertEqual(dumped.returncode, 0, dumped.stderr)
            self.assertIn("A3", dumped.stdout)
            self.assertIn("15", dumped.stdout)


if __name__ == "__main__":
    unittest.main()
