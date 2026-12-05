import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from local_ai_harness import cli, log_analysis
from local_ai_harness.source_evidence_eval import evaluate_source_evidence
from tests.support import ROOT


class SourceEvidenceEval(unittest.TestCase):
    def run_eval(self, records):
        stdout = StringIO()
        with redirect_stdout(stdout):
            code = cli.main(["eval", "--records", str(records)])
        return code, json.loads(stdout.getvalue())

    def test_eval_checks_the_exact_claim_source_and_quote_for_notice_and_poster(self):
        with TemporaryDirectory() as directory:
            records = Path(directory)
            code, report = self.run_eval(records)
            saved = json.loads(next(records.glob("*.json")).read_bytes())

        self.assertEqual(code, 0)
        self.assertEqual(saved["report"], report)
        evidence = report.get("source_evidence", {})
        accepted = {case["id"]: case["accepted"] for case in evidence.get("cases", [])}
        self.assertEqual(accepted, {
            "notice-exact": True,
            "notice-wrong-source": False,
            "notice-other-source": False,
            "notice-wrong-quote": False,
            "notice-wrong-value": False,
            "poster-exact": True,
            "poster-wrong-source": False,
            "poster-other-source": False,
            "poster-wrong-quote": False,
        })
        self.assertEqual((evidence["passed"], evidence["total"]), (9, 9))

    def test_eval_fails_if_an_expected_quote_is_missing_from_its_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "fixtures", root / "fixtures")
            shutil.copytree(ROOT / "examples/sora-art-market", root / "examples/sora-art-market")
            notice = root / "examples/sora-art-market/notice.txt"
            text = notice.read_text(encoding="utf-8")
            notice.write_text(text.replace("45,000", "50,000"), encoding="utf-8")
            with patch.object(log_analysis, "ROOT", root):
                code, report = self.run_eval(root / "records")

        self.assertEqual(code, 1)
        self.assertEqual(report["passed"], 12)
        cases = {case["id"]: case for case in report["source_evidence"]["cases"]}
        self.assertFalse(cases["notice-exact"]["passed"])
        self.assertTrue(cases["poster-exact"]["passed"])

    def test_evidence_value_must_be_present_in_the_exact_source_quote(self):
        fixture = json.loads((ROOT / "fixtures/source-evidence.json").read_bytes())
        fixture["answers"]["notice-booth-fee"]["value"] = 50000
        fixture["cases"][0]["candidate"]["value"] = 50000
        sample = ROOT / "examples/sora-art-market"
        result = evaluate_source_evidence((sample / "notice.txt").read_text(encoding="utf-8"),
                                          (sample / "poster.png").read_bytes(), fixture)
        self.assertFalse(result["cases"][0]["source_verified"])

    def test_eval_applies_its_size_limit_to_both_sources(self):
        for source in ("notice.txt", "poster.png"):
            with self.subTest(source=source), TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(ROOT / "fixtures", root / "fixtures")
                sample = root / "examples/sora-art-market"
                shutil.copytree(ROOT / "examples/sora-art-market", sample)
                (sample / source).write_bytes(b"a" * (log_analysis.INPUT_BYTES + 1))
                with patch.object(log_analysis, "ROOT", root):
                    code, report = self.run_eval(root / "records")
                self.assertEqual((code, report), (1, {"error": "input_limit"}))

    def test_eval_fails_if_the_poster_transcript_refers_to_different_image_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "fixtures", root / "fixtures")
            shutil.copytree(ROOT / "examples/sora-art-market", root / "examples/sora-art-market")
            poster = root / "examples/sora-art-market/poster.png"
            with poster.open("ab") as stream:
                stream.write(b"changed")
            with patch.object(log_analysis, "ROOT", root):
                code, report = self.run_eval(root / "records")

        self.assertEqual(code, 1)
        cases = {case["id"]: case for case in report["source_evidence"]["cases"]}
        self.assertFalse(cases["poster-exact"]["passed"])
        self.assertTrue(cases["notice-exact"]["passed"])
