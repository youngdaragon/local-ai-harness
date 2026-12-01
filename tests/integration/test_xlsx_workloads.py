import json
from datetime import date
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZIP_DEFLATED, ZipFile

from tests.support import ROOT

try:
    from openpyxl import Workbook
except ImportError:
    Workbook = None


HARNESS = ROOT / "harness.py"


@unittest.skipIf(Workbook is None, "requires optional openpyxl dependency")
class XLSXWorkloadCLI(unittest.TestCase):
    def run_cli(self, root, *args, code=0):
        result = subprocess.run([sys.executable, str(HARNESS), *args], cwd=root,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["model_calls"], 0)
        return output

    def test_report_matches_csv_without_writing_workbook(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            workbook = Workbook()
            for row in [("won",), (120,), (" -2 ",)]:
                workbook.active.append(row)
            path = root / "amounts.XLSX"
            workbook.save(path)
            original = path.read_bytes()
            (root / "amounts.csv").write_text("won\n120\n -2 \n")
            args = ("report", "--period", "week", "--reason", "approved", "--input")
            csv_result = self.run_cli(root, *args, "amounts.csv")
            self.assertIn("Total (KRW): 118\n", csv_result["result"])
            self.assertEqual(self.run_cli(root, *args, path.name), csv_result)
            self.assertEqual(path.read_bytes(), original)

    def test_monthly_report_uses_native_excel_dates_and_iso_strings(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            workbook = Workbook()
            for row in [("date", "won"), (date(2026, 10, 31), 1000), ("2026-11-01", 9000)]:
                workbook.active.append(row)
            path = root / "amounts.xlsx"
            workbook.save(path)
            args = ("report", "--input", path.name, "--reason", "approved", "--period")
            self.assertIn("Total (KRW): 1000\n", self.run_cli(root, *args, "2026-10")["result"])
            self.assertIn("Total (KRW): 9000\n", self.run_cli(root, *args, "2026-11")["result"])
            self.assertIn("Total (KRW): 10000\n", self.run_cli(root, *args, "All payments")["result"])
            workbook.active.append(("2026-04-31", 1))
            workbook.save(path)
            self.assertEqual(self.run_cli(root, *args, "2026-11", code=1)["error"], "invalid_report_date")

    def test_reconcile_reads_two_named_sheets_and_mixed_inputs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            workbook = Workbook()
            workbook.active.title = "주문 내역"
            payments = workbook.create_sheet("입금 내역")
            for row in [("id", "won"), ("0012", 120), ("12", 8)]:
                workbook.active.append(row)
            for row in [("id", "won", "memo"), (None, 20, "주문번호:0012"), ("0012", 99), ("12", 8)]:
                payments.append(row)
            path = root / "ledger.xlsx"
            workbook.save(path)
            original = path.read_bytes()
            (root / "orders.csv").write_text("id,won\n0012,120\n12,8\n")
            (root / "payments.csv").write_text("id,won,memo\n,20,주문번호:0012\n0012,99,\n12,8,\n",
                                              encoding="utf-8")
            csv_result = self.run_cli(root, "reconcile", "--orders", "orders.csv", "--payments", "payments.csv")
            self.assertEqual(csv_result["result"], {"0012": -1})
            self.assertEqual(self.run_cli(root, "reconcile", "--orders", path.name, "--orders-sheet", "주문 내역",
                                          "--payments", path.name, "--payments-sheet", "입금 내역"), csv_result)
            self.assertEqual(self.run_cli(root, "reconcile", "--orders", "orders.csv",
                                          "--payments", path.name, "--payments-sheet", "입금 내역"), csv_result)
            self.assertEqual(path.read_bytes(), original)

    def test_dedup_matches_csv_with_explicit_sheet(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            workbook = Workbook()
            workbook.create_sheet("Customers")
            for row in [("id", "name"), ("0001", " Ｎｏｖａ "), ("0001", "Nova"), ("1", "Other")]:
                workbook["Customers"].append(row)
            path = root / "customers.xlsx"
            workbook.save(path)
            original = path.read_bytes()
            (root / "customers.csv").write_text("id,name\n0001, Ｎｏｖａ \n0001,Nova\n1,Other\n", encoding="utf-8")
            csv_result = self.run_cli(root, "dedup", "--input", "customers.csv")
            self.assertEqual(csv_result["result"], {"0001": "Nova", "1": "Other"})
            self.assertEqual(self.run_cli(root, "dedup", "--input", path.name, "--sheet", "Customers"), csv_result)
            self.assertEqual(path.read_bytes(), original)

    def test_reconcile_rejects_invalid_amount_before_memo_resolution(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            workbook = Workbook()
            workbook.active.append(("id", "won", "memo"))
            workbook.active.append((None, None, "Maybe 0012 or 0013"))
            workbook.save(root / "payments.xlsx")
            (root / "orders.csv").write_text("id,won\n0012,100\n0013,50\n")
            (root / "note.txt").write_text("Order 0012 is correct.")
            self.assertEqual(self.run_cli(root, "reconcile", "--orders", "orders.csv", "--payments",
                                          "payments.xlsx", "--note", "note.txt", code=1)["error"], "invalid_amount")

    def test_report_ignores_unused_workbook_columns(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            workbook = Workbook()
            workbook.active.append(("reference", None, "won", date(2026, 11, 1)))
            workbook.active.append(("note", None, 3, "=2+3"))
            workbook.save(root / "input.xlsx")
            result = self.run_cli(root, "report", "--input", "input.xlsx", "--period", "week", "--reason", "approved")
            self.assertIn("Total (KRW): 3\n", result["result"])

    def test_invalid_relationship_xml_returns_a_cli_error(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            Workbook().save(root / "original.xlsx")
            with ZipFile(root / "original.xlsx") as original, ZipFile(root / "broken.xlsx", "w") as broken:
                for name in original.namelist():
                    contents = b"<Relationships>" if name == "xl/_rels/workbook.xml.rels" else original.read(name)
                    broken.writestr(name, contents)
            self.assertEqual(self.run_cli(root, "dedup", "--input", "broken.xlsx", code=1)["error"], "invalid_xlsx")

    def test_workbook_size_limits_return_input_error(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            workbook = Workbook()
            workbook.active.append(("won",))
            workbook.active["Z5000"] = 3
            workbook.save(root / "wide.xlsx")
            (root / "large.xlsx").write_bytes(bytes(1024 * 1024 + 1))
            with ZipFile(root / "expanded.xlsx", "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr("large.xml", bytes(16 * 1024 * 1024 + 1))
            with ZipFile(root / "merged.xlsx", "w") as archive:
                archive.writestr("xl/worksheets/sheet1.xml",
                                 '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                                 '<mergeCells><mergeCell ref="A1:XFD1048576"/></mergeCells></worksheet>')
            for name in ("wide.xlsx", "large.xlsx", "expanded.xlsx", "merged.xlsx"):
                with self.subTest(name=name):
                    self.assertEqual(self.run_cli(root, "report", "--input", name, "--period", "week",
                                                  "--reason", "approved", code=1)["error"], "input_limit")

    def test_invalid_xlsx_values_and_columns_report_errors(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "input.xlsx"
            for rows, merged, error in [
                ([("id", "won"), ("A", "=2+3")], None, "invalid_xlsx_cell:B2"),
                ([("id", "won"), ("A", "#DIV/0!")], None, "invalid_xlsx_cell:B2"),
                ([("id", "won"), ("A", None)], None, "invalid_amount"),
                ([("id", "won"), ("A", 3.5)], None, "invalid_xlsx_cell:B2"),
                ([("id", "won"), ("A", True)], None, "invalid_xlsx_cell:B2"),
                ([("id", "won"), ("A", 10**15)], None, "invalid_xlsx_cell:B2"),
                ([("id", "won"), ("A", 3), ("B", None)], "B2:B3", "xlsx_merged_cells"),
                ([("won", None), (3, None)], "A1:B1", "xlsx_merged_cells"),
                ([("id", "won", "won"), ("A", 2, 3)], None, "invalid_columns"),
                ([("id", "amount"), ("A", 2)], None, "invalid_columns"),
                ([("id", "won")], None, "incomplete_xlsx"),
                ([("won",), (3, "unlabeled")], None, "invalid_columns"),
                ([("id", None, "won"), ("A", "unlabeled", 3)], None, "invalid_columns"),
            ]:
                with self.subTest(rows=rows, merged=merged):
                    workbook = Workbook()
                    for row in rows:
                        workbook.active.append(row)
                    if merged:
                        workbook.active.merge_cells(merged)
                    workbook.save(path)
                    original = path.read_bytes()
                    self.assertEqual(self.run_cli(root, "report", "--input", path.name, "--period", "week",
                                                  "--reason", "approved", code=1)["error"], error)
                    self.assertEqual(path.read_bytes(), original)

    def test_sheet_errors_and_numeric_id_with_leading_zero_format(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "customers.xlsx"
            workbook = Workbook()
            sheet = workbook.create_sheet("Customers")
            sheet.append(("id", "name"))
            sheet.append((12, "Nova"))
            sheet["A2"].number_format = "0000"
            workbook.save(path)
            args = ("dedup", "--input", path.name)
            for sheet_args, error in [((), "xlsx_sheet_required"), (("--sheet", "customers"), "xlsx_sheet_not_found"),
                                      (("--sheet", "Customers"), "invalid_xlsx_cell:A2")]:
                with self.subTest(sheet_args=sheet_args):
                    self.assertEqual(self.run_cli(root, *args, *sheet_args, code=1)["error"], error)
            path.write_bytes(b"not a workbook")
            self.assertEqual(self.run_cli(root, *args, code=1)["error"], "invalid_xlsx")


class CSVWorkloadWithoutSitePackages(unittest.TestCase):
    def test_csv_remains_available_without_optional_dependency(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "amounts.csv").write_text("won\n3\n")
            args = [sys.executable, "-S", str(HARNESS), "report", "--period", "week", "--reason", "approved",
                    "--input"]
            result = subprocess.run([*args, "amounts.csv"], cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Total (KRW): 3\n", json.loads(result.stdout)["result"])
            result = subprocess.run([*args, "amounts.xlsx"], cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(json.loads(result.stdout), {"error": "xlsx_requires_openpyxl", "model_calls": 0})
            result = subprocess.run([*args, "amounts.csv", "--sheet", "Sheet"], cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(json.loads(result.stdout), {"error": "sheet_requires_xlsx", "model_calls": 0})
