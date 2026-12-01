"""Reconciliation through the bot's normal harness entry point."""
from contextlib import redirect_stdout
from io import StringIO
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from local_ai_harness.tasks import workloads
from tests.support import ROOT


class ReconcileDetails(unittest.TestCase):
    @unittest.skipUnless(find_spec('openpyxl'), 'requires optional openpyxl dependency')
    def test_parallel_mixed_inputs_join_even_with_unassigned(self):
        import openpyxl
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            book = openpyxl.Workbook()
            book.active.title = "Expected"
            book.active.append(["id", "won"])
            book.active.append(["001", 100])
            book.save(root / "ledger.xlsx")
            book.close()
            payments = root / "actual.csv"
            payments.write_text("id,won,memo\n001,60,\n,4,unknown\n,15,order #001\n")
            args = SimpleNamespace(workload=workloads.reconcile, details=True, orders=root / "ledger.xlsx",
                                   orders_sheet="Expected", payments=payments, note=None)
            before = [path.read_bytes() for path in [args.orders, payments]]
            barrier = Barrier(2, timeout=2)
            read_rows = workloads.rows

            def concurrent_read(*args, **kwargs):
                barrier.wait()
                return read_rows(*args, **kwargs)

            output = StringIO()
            with patch("local_ai_harness.tasks.workloads.rows", side_effect=concurrent_read), redirect_stdout(output):
                self.assertEqual(workloads.run(args), 2)
            result = json.loads(output.getvalue())
            self.assertEqual(result["model_calls"], 0)
            self.assertEqual(result["result"]["differences"]["001"], -25)
            self.assertEqual(result["result"]["unassigned"][0]["record"], 2)
            self.assertEqual(result["result"]["unassigned"][0]["won"], 4)
            self.assertEqual(result["result"]["payments"]["001"][1]["basis"], "order #001")
            self.assertEqual(before, [path.read_bytes() for path in [args.orders, payments]])

    def test_both_bad_files_named(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(workload=workloads.reconcile, details=True, orders=root / "missing.csv",
                                   payments=root / "also-missing.csv", note=None)
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(workloads.run(args), 1)
            errors = json.loads(output.getvalue())["result"]["errors"]
            self.assertEqual([error["role"] for error in errors], ["orders", "payments"])

    def test_all_invalid_amounts_have_record_evidence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            orders, payments = root / "orders.csv", root / "paid.csv"
            orders.write_text("id,won\nA,10\n")
            payments.write_text("id,won\nA,1.5\nA,none\n")
            args = SimpleNamespace(workload=workloads.reconcile, details=True, orders=orders,
                                   payments=payments, note=None)
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(workloads.run(args), 1)
            report = json.loads(output.getvalue())["result"]
            self.assertEqual([row["record"] for row in report["errors"]], [1, 2])
            self.assertNotIn("totals", report)

    def test_abstention_keeps_all_payments_and_bounds_correction_attempts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            orders, payments, note = (root / name for name in ("orders.csv", "paid.csv", "note.txt"))
            orders.write_text("id,won\nA,10\nB,10\n")
            payments.write_text("id,won,memo\n,1,A or B\n,2,A or B\nA,3,\n")
            note.write_text("A or B")
            args = SimpleNamespace(details=True, orders=orders, payments=payments, note=note)
            with patch("local_ai_harness.tasks.workloads.choose", side_effect=workloads.Hold("unsupported_answer")) as choose:
                report = workloads.reconcile(args, {})
            choose.assert_called_once()
            self.assertEqual([row["won"] for row in report["unassigned"]], [1, 2])
            self.assertEqual(report["differences"], {"A": -7, "B": -10})

    def test_both_commands_hold_unknown_order_id_and_details_account_for_surplus(self):
        import subprocess
        import sys
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "orders.csv").write_text("id,won\nA,20\n")
            (root / "paid.csv").write_text("id,won\nX,7\n")
            command = [sys.executable, str(ROOT / "harness.py"), "reconcile",
                       "--orders", "orders.csv", "--payments", "paid.csv"]
            detailed = subprocess.run([*command, "--details"], cwd=root, capture_output=True, text=True)
            self.assertEqual(detailed.returncode, 2, detailed.stderr)
            report = json.loads(detailed.stdout)["result"]
            self.assertEqual(report["unassigned"][0]["reason"], "unknown_order_id")
            self.assertEqual(report["totals"], {"ordered": 20, "received": 7, "assigned": 0, "unassigned": 7})
            plain = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(plain.returncode, 2, plain.stderr)
            self.assertEqual(json.loads(plain.stdout), {"hold": "unknown_order_id", "model_calls": 0})

    def test_correction_quotes_note_and_missing_note_reported_once(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            orders, payments, note = (root / name for name in ("orders.csv", "paid.csv", "note.txt"))
            orders.write_text("id,won\nA,7\nB,5\n")
            payments.write_text("id,won,memo\n,7,A or B\n,1,A or B\n")
            args = SimpleNamespace(details=True, orders=orders, payments=payments, note=note)
            report = workloads.reconcile(args, {})
            self.assertEqual([row["role"] for row in report["errors"]], ["note"])
            self.assertEqual(report["errors"][0]["payment_record"], 1)
            self.assertNotIn("record", report["errors"][0])
            self.assertEqual(len(report["unassigned"]), 2)
            note.write_text("Match A.")
            with patch("local_ai_harness.tasks.workloads.choose", return_value=("A", "Match A.")):
                report = workloads.reconcile(args, {})
            self.assertEqual(report["payments"]["A"], [{"record": 1, "won": 7, "field": "note", "basis": "Match A."}])

    def test_order_errors_are_identified_and_plain_csv_retains_error_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            orders, payments = root / "orders.csv", root / "paid.csv"
            orders.write_text("id,won\nA,7\nA,8\n,10\n")
            payments.write_text("id,won\n,1\nB,invalid\n")
            args = SimpleNamespace(details=True, orders=orders, payments=payments, note=None)
            report = workloads.reconcile(args, {})
            self.assertEqual([(row["role"], row["record"]) for row in report["errors"]],
                             [("orders", 2), ("orders", 3), ("payments", 2)])
            args.details = False
            with self.assertRaisesRegex(workloads.InputError, "ambiguous_order_id"):
                workloads.reconcile(args, {})
            orders.write_text("id,won\nA,7\n")
            with self.assertRaisesRegex(workloads.Hold, "unassigned_payment"):
                workloads.reconcile(args, {})
