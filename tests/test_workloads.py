import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave


class WorkloadCLI(unittest.TestCase):
    def test_dedup_details_returns_confirmed_customers_alongside_conflict(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "customers.csv").write_text(
                "id,name\nC-3301,Yoonseul Bak\nC-3301,yoonseul  bak\n"
                "C-3302,Draven Okpara\nC-3302,Draven Okafor\n"
                "C-3303,Mireu Tan\nC-3304, Ilse Varga \n", encoding="utf-8")
            (root / "note.txt").write_text(
                "C-3302는 법적 이름을 확인 중이니 임의로 하나를 고르지 마세요.", encoding="utf-8")
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1] / "harness.py"),
                 "dedup", "--details", "--task-id", "customer-review", "--input", "customers.csv",
                 "--note", "note.txt"], cwd=root, capture_output=True, text=True)
            self.assertEqual(process.returncode, 2, process.stdout + process.stderr)
            report = json.loads(process.stdout)["result"]
            self.assertEqual(report["task_id"], "customer-review")
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["result"], {
                "C-3301": "Yoonseul Bak", "C-3303": "Mireu Tan", "C-3304": "Ilse Varga"})
            self.assertEqual(report["evidence"]["C-3301"], [
                {"record": 1, "name": "Yoonseul Bak"}, {"record": 2, "name": "yoonseul  bak"}])
            self.assertEqual([row["record"] for row in report["unverified"][0]["evidence"]], [3, 4])
            self.assertEqual(report["unverified"][0]["id"], "C-3302")
            self.assertEqual(report["unverified"][0]["note"][0]["line"], 1)
            self.assertEqual(json.loads(process.stdout)["model_calls"], 0)
            (root / "note.txt").write_text("C-3302: Draven Okafor", encoding="utf-8")
            confirmed = subprocess.run(process.args, cwd=root, capture_output=True, text=True)
            self.assertEqual(confirmed.returncode, 0, confirmed.stdout + confirmed.stderr)
            corrected = json.loads(confirmed.stdout)["result"]
            self.assertEqual(corrected["result"]["C-3302"], "Draven Okafor")
            self.assertEqual(corrected["evidence"]["C-3302"][-1],
                             {"line": 1, "quote": "C-3302: Draven Okafor"})

    def test_unrelated_quote_cannot_assign_team_or_report_reason(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from local_ai_harness.tasks import workloads
        with TemporaryDirectory() as tmp:
            rules, data, note = [Path(tmp) / name for name in ("teams.json", "data.csv", "note.txt")]
            rules.write_text('{"repair":["printer repair"],"sales":["new sales"]}')
            data.write_text("won\n7\n")
            note.write_text("We need assistance.")
            with patch("local_ai_harness.tasks.workloads.choose", return_value=("repair", "We")), self.assertRaises(workloads.Hold):
                workloads.assign(SimpleNamespace(rules=rules, text="We need assistance."), {})
            with patch("local_ai_harness.tasks.workloads.choose", return_value=("cancel", "We")), self.assertRaises(workloads.Hold):
                workloads.report(SimpleNamespace(input=data, period="today", reason=None, note=note,
                                                 reason_code=["cancel", "discount"]), {})

    def test_korean_inflected_words_support_configured_vocabulary(self):
        from local_ai_harness.tasks.workloads import supports
        self.assertTrue(supports("주문을 취소했습니다", ["승인 취소"]))
        self.assertTrue(supports("프린터가 고장났어요", ["프린터 수리"]))
        self.assertFalse(supports("취소선이 있습니다", ["승인 취소"]))
        self.assertTrue(supports("환불요청서를 제출", ["환불요청"]))

    def test_new_inputs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "orders.csv").write_text("id,won\nN,120\n")
            (root / "paid.csv").write_text("id,won\nN,19\nN,99\n")
            (root / "names.csv").write_text("id,name\nJ, Nova \nJ,Nova\n")
            (root / "rules.json").write_text('{"support":["printer"],"billing":["invoice"]}')
            (root / "config.json").write_text('{"service":{"ttl":9}}')
            (root / "guide.md").write_text("Use service.ttl here\n")
            (root / "meeting.txt").write_text("Decision: ship. Action: Pat will notify by Tuesday.")
            with wave.open(str(root / "silent.wav"), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(3200))
            (root / "unassigned.csv").write_text("id,won\n,7\n")
            (root / "conflict.csv").write_text("id,name\nJ,Nova\nJ,Nuevo\n")
            (root / "memo.csv").write_text("id,won,memo\n,35,order #N\n,85,주문번호:N\n", encoding="utf-8")
            cases = [
                ("reconcile --orders orders.csv --payments memo.csv", 0, {}),
                ("reconcile --orders orders.csv --payments unassigned.csv", 2, "unassigned_payment"),
                ("dedup --input conflict.csv", 2, "conflicting_names"),
                ("reconcile --orders orders.csv --payments paid.csv", 0, {"N": -2}),
                ("dedup --input names.csv", 0, {"J": "Nova"}),
                ("assign --rules rules.json --text printer", 0, ["support"]),
                ("report --input paid.csv --period week --reason approved", 0, "118"),
                ("search --root . --term ttl --glob *.md", 0, "guide.md:1"),
                ("impact --config config.json --key service.ttl --new 10 --root .", 0, "guide.md:1"),
                ("minutes --transcript meeting.txt", 0, "Tuesday"),
                ("minutes --audio silent.wav", 2, "no_signal"),
                ("search --root . --term absent", 2, "no_matches"),
                ("impact --config config.json --key missing --new 2 --root .", 2, "unknown_key"),
                ("report --input paid.csv --period week", 2, "missing_reason"),
            ]
            for args, code, expected in cases:
                with self.subTest(args=args):
                    result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "harness.py"),
                                             *args.split()], cwd=root, capture_output=True, text=True)
                    self.assertEqual(result.returncode, code, result.stderr)
                    value = json.loads(result.stdout)
                    self.assertEqual(value["model_calls"], 0)
                    if isinstance(expected, str):
                        self.assertIn(expected, json.dumps(value))
                    else:
                        self.assertEqual(value["result"], expected)
