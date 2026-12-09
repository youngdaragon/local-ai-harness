import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from local_ai_harness import log_analysis as harness
from tests.support import ROOT
from tests.support.gateway_fixture_env import setUpModule
from tests.support.reviewers import run_fake_reviewers


class Rules(unittest.TestCase):
    def test_existing_answers(self):
        cases = json.loads((ROOT / "fixtures/cases.json").read_bytes())["cases"]
        answers = json.loads((ROOT / "fixtures/answers.json").read_bytes())["answers"]
        self.assertEqual(len(cases), 12)
        expected = {row["id"]: row["expected"] for row in answers}
        for case in cases:
            with self.subTest(case=case["id"]):
                result = harness.assess(case["log"], case["target_request_id"])
                self.assertEqual(result["result"], expected[case["id"]])
                self.assertEqual(result["stages"]["ollama"]["calls"], 0)

    def test_eval_cli_passes_all_cases_without_network_or_external_processes(self):
        script = """\
import os
import runpy
import sys

def forbid_external_calls(event, args):
    if event.startswith("socket.") or event in (
        "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile"
    ):
        print(f"Unexpected external call during eval: {event}", file=sys.stderr, flush=True)
        os._exit(1)

sys.addaudithook(forbid_external_calls)
sys.argv = ["harness.py", "eval", "--records", sys.argv[1]]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        with TemporaryDirectory() as records:
            process = subprocess.run(
                [sys.executable, "-c", script, records], cwd=ROOT,
                capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(process.stdout)
        self.assertEqual((report["passed"], report["total"], len(report["cases"])), (12, 12, 12))
        for case in report["cases"]:
            with self.subTest(case=case["id"]):
                self.assertTrue(case["passed"])
                for provider in ("ollama", "free", "paid"):
                    self.assertEqual(case["stages"][provider]["calls"], 0, provider)

    def test_jsonl_exact_match_and_empty_error(self):
        log = '\n'.join([
            '{"req":"r-10","event":"request_end","outcome":"ok"}',
            '{"req":"r-1","event":"request_end","outcome":"failed","error":""}',
        ])
        result = harness.assess(log, "r-1", "jsonl")
        self.assertEqual(result["result"], {
            "status": "UNKNOWN", "evidence_lines": [2], "abstain": True,
        })
        self.assertFalse(result["needs_review"])

    def test_malformed_input_cannot_hide_conflict(self):
        result = harness.assess(
            '{"req":"r","event":"request_end","outcome":"ok"}\n{"req":"r",',
            "r", "jsonl",
        )
        self.assertTrue(result["needs_review"])
        self.assertEqual(result["result"]["status"], "UNKNOWN")

    def test_invalid_terminal_record_takes_priority_over_conflict(self):
        report = harness.assess("\n".join([
            "req=r event=request_end outcome=ok",
            "req=r event=request_end outcome=failed error=RATE_LIMITED",
            "req=r event=request_end outcome=other",
        ]), "r")
        self.assertTrue(report["needs_review"])
        self.assertEqual(report["review"]["reason"], "invalid_input")
        self.assertEqual(report["result"], {
            "status": "UNKNOWN", "evidence_lines": [1, 2, 3], "abstain": True,
        })

    def test_explicit_error_codes_ok_and_unknown_are_not_abstentions(self):
        for code in ("OK", "UNKNOWN"):
            with self.subTest(code=code):
                report = harness.assess(
                    f"req=r event=request_end outcome=failed error={code}", "r",
                )
                self.assertFalse(report["needs_review"])
                self.assertEqual(report["result"], {
                    "status": code, "evidence_lines": [1], "abstain": False,
                })

    def test_equal_code_and_status_labels_can_still_conflict(self):
        for first, second in (
            ("outcome=ok", "outcome=failed error=OK"),
            ("outcome=failed error=REDACTED", "outcome=failed error=UNKNOWN"),
        ):
            with self.subTest(first=first, second=second):
                report = harness.assess("\n".join(
                    f"req=r event=request_end {fields}" for fields in (first, second)
                ), "r")
                self.assertEqual(report["stages"]["rules"]["reason"], "conflict")
                self.assertEqual(report["result"], {
                    "status": "UNKNOWN", "evidence_lines": [1, 2], "abstain": True,
                })

class Ollama(unittest.TestCase):
    def setUp(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        self.requests = []
        self.provider_status = None
        self.generation = {
            "model": "gemma3:1b", "done": True, "done_reason": "stop",
            "response": '{"decision":"FAILED","evidence_lines":[2]}',
            "prompt_eval_count": 91, "eval_count": 12,
        }
        case = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.reply({"models": [{
                    "name": "gemma3:1b",
                    "digest": "97558784bdc9175075a72655bf360b15da17df6b3b9e5182af9f8c0c8e58ba7c",
                }]})

            def do_POST(self):
                from time import sleep
                case.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if case.provider_status:
                    self.send_response(case.provider_status)
                    self.send_header("Retry-After", "Thu, 09 Oct 2025 08:53:20 GMT")
                    self.send_header("Authorization", "PRIVATE_HEADER")
                    self.end_headers()
                    self.wfile.write(b'{"error":"PRIVATE_BODY"}')
                    return
                if case.generation is None:
                    sleep(2)
                    return
                self.reply(case.generation)

            def reply(self, data):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data if isinstance(data, bytes) else json.dumps(data).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def run_case(self, timeout=3):
        return harness.assess(
            '{"req":"r","event":"request_start"}\n'
            '{"req":"r","event":"request_end","result":{"outcome":"failed","error":"RATE_LIMITED"}}',
            "r", "jsonl", model="gemma3:1b", ollama_port=self.server.server_port,
            ollama_timeout=timeout,
        )

    def test_only_verified_result_completes_and_tokens_are_recorded(self):
        report = self.run_case()
        self.assertEqual(report["result"], {
            "status": "RATE_LIMITED", "evidence_lines": [2], "abstain": False,
        })
        self.assertEqual(report["stages"]["ollama"]["input_tokens"], 91)
        self.assertEqual(report["stages"]["ollama"]["output_tokens"], 12)
        self.assertFalse(report["needs_review"])
        self.assertEqual(self.requests[0]["options"]["num_predict"], 128)

    def test_provider_http_error_and_retry_date_are_observable_on_hold(self):
        self.provider_status = 503
        report = self.run_case()
        ollama = report["stages"]["ollama"]
        self.assertTrue(report["needs_review"])
        self.assertEqual(ollama["reason"], "http_503")
        self.assertEqual(ollama.get("provider_observation"), {
            "model": "gemma3:1b", "model_source": "requested",
            "errors": [{"kind": "provider_error", "http_status": 503,
                                            "retry_after_ms": None, "retry_at_ms": 1760000000000}],
            "input_tokens": None, "output_tokens": None,
        })
        self.assertNotIn("PRIVATE_", json.dumps(report))

    def test_approved_local_model_runs_without_laya_and_records_direct_delivery(self):
        with TemporaryDirectory() as directory:
            traces = Path(directory) / "traces"
            with patch.dict("os.environ", {"HARNESS_LAYA_ROOT": str(Path(directory) / "no-router"),
                                          "HARNESS_GATEWAY_TRACES": str(traces)}):
                report = self.run_case()
            self.assertEqual(report["result"], {
                "status": "RATE_LIMITED", "evidence_lines": [2], "abstain": False,
            })
            self.assertEqual(report["stages"]["ollama"]["calls"], 1)
            self.assertEqual(len(self.requests), 1)
            events = [json.loads(line) for line in next(traces.glob("*.jsonl")).read_text().splitlines()]
            self.assertEqual([event["event"] for event in events],
                             ["route_start", "backend_start", "backend_return"])
            self.assertEqual(events[0]["routing"], "fixed_local")
            self.assertEqual(events[1]["policy"], "fixed_local")
            self.assertIsNone(events[1]["decision"])
            self.assertTrue(all(event["model"] == "gemma3:1b" and event["role"] == "verify log outcome"
                                for event in events))

    def test_upstream_failure_label_cannot_complete_verification(self):
        self.generation = {"failure": "verified"}
        report = self.run_case()
        self.assertTrue(report["needs_review"])
        self.assertEqual(report["result"], {
            "status": "UNKNOWN", "evidence_lines": [2], "abstain": True,
        })
        self.assertNotEqual(report["stages"]["ollama"]["reason"], "verified")
        self.assertEqual(report["stages"]["free"]["reason"], "unconfigured")

    def test_nested_failure_codes_require_failed_decision(self):
        self.generation["response"] = '{"decision":"FAILED","evidence_lines":[1]}'
        for code in ("OK", "UNKNOWN"):
            with self.subTest(code=code):
                report = harness.assess(json.dumps({
                    "req": "r", "event": "request_end",
                    "result": {"outcome": "failed", "error": code},
                }), "r", "jsonl", model="gemma3:1b", ollama_port=self.server.server_port)
                self.assertEqual(report["stages"]["ollama"]["reason"], "verified")
                self.assertEqual(report["result"], {
                    "status": code, "evidence_lines": [1], "abstain": False,
                })

    def test_rejects_invalid_output_and_evidence(self):
        for response, reason in [
            ("{", "invalid_output"),
            ('{"decision":"FAILED","evidence_lines":[1]}', "evidence_mismatch"),
            ('{"decision":"FAILED","evidence_lines":[]}', "evidence_mismatch"),
            ('{"decision":"OK","evidence_lines":[2]}', "evidence_mismatch"),
        ]:
            with self.subTest(response=response):
                self.generation["response"] = response
                report = self.run_case()
                self.assertEqual(report["stages"]["ollama"]["reason"], reason)
                self.assertTrue(report["needs_review"])

    def test_timeout_and_connection_failure(self):
        self.generation = None
        report = self.run_case(timeout=0.75)
        self.assertEqual(report["stages"]["ollama"]["reason"], "timeout")
        self.assertIsNone(report["stages"]["ollama"]["output_tokens"])
        self.server.shutdown()
        self.server.server_close()
        report = self.run_case()
        self.assertEqual(report["stages"]["ollama"]["reason"], "connection_failure")

    def test_rejects_unapproved_model(self):
        report = harness.assess(
            '{"req":"r","event":"request_end","result":{"outcome":"ok"}}',
            "r", "jsonl", model="remote:cloud", ollama_port=self.server.server_port,
        )
        self.assertEqual(report["stages"]["ollama"]["reason"], "model_unapproved")
        self.assertEqual(self.requests, [])

    def test_rejects_duplicate_metadata_before_normalizing_response(self):
        acceptable = json.dumps(self.generation).encode()
        self.generation = b'{"model":"unexpected",' + acceptable[1:]
        report = self.run_case()
        self.assertEqual(report["stages"]["ollama"]["reason"], "invalid_output")

class FreeReview(unittest.TestCase):
    def setUp(self):
        run_fake_reviewers(self)

    LOG = ('{"req":"private-account@example.com","event":"request_end",'
           '"result":{"outcome":"failed","error":"SECRET_KEY","note":"PRIVATE_VALUE"}}')

    def test_configured_adapter_receives_only_projected_evidence(self):
        import sys
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            adapter = Path(directory) / "adapter.py"
            adapter.write_text(
                'import json, sys\n'
                'data = sys.stdin.read()\n'
                'packet = json.loads(data)\n'
                'assert packet["records"] == [[1, "FAILED"]]\n'
                'assert "private" not in data and "SECRET" not in data and "PRIVATE" not in data\n'
                'assert packet["limits"]["output_tokens"] == 128\n'
                'print(json.dumps({"outcome": "reviewed",'
                '"result": {"decision": "FAILED", "evidence_lines": [1]}}))\n',
                encoding="utf-8",
            )
            report = harness.assess(
                self.LOG, "private-account@example.com", "jsonl", model="not-installed",
                free_config={"provider": "grok", "argv": [sys.executable, str(adapter)]},
            )
            self.assertEqual(report["result"]["status"], "SECRET_KEY")
            self.assertIsNone(report["stages"]["free"]["input_tokens"])
            self.assertEqual(report["stages"]["free"]["calls"], 1)
            self.assertEqual(report["stages"]["paid"]["calls"], 0)

    def test_reports_distinct_failures_and_local_evidence(self):
        import sys

        for outcome in ("denied", "quota", "auth_required", "evidence_mismatch", "unconfigured"):
            with self.subTest(outcome=outcome):
                reply = {"outcome": outcome}
                if outcome == "evidence_mismatch":
                    reply = {"outcome": "reviewed", "result": {
                        "decision": "FAILED", "evidence_lines": [2],
                    }}
                config = None if outcome == "unconfigured" else {
                    "provider": "opencode",
                    "argv": [sys.executable, "-c", f"print({json.dumps(reply)!r})"],
                }
                report = harness.assess(
                    self.LOG, "private-account@example.com", "jsonl",
                    model="not-installed", free_config=config,
                )
                self.assertEqual(report["stages"]["free"]["reason"], outcome)
                self.assertEqual(report["stages"]["free"]["calls"], int(config is not None))
                self.assertEqual(report["result"]["evidence_lines"], [1])
                self.assertTrue(report["needs_review"])
                self.assertEqual(report["review"]["failed_stage"], "free")
                self.assertEqual(report["stages"]["paid"]["output_tokens"], 0)

    def test_unverifiable_input_never_reaches_adapter(self):
        import sys

        report = harness.assess(
            '{"req":"r","event":"request_end","outcome":"other"}', "r", "jsonl",
            free_config={"provider": "grok", "argv": [sys.executable, "-c", "raise SystemExit(1)"]},
        )
        self.assertTrue(report["needs_review"])
        self.assertEqual(report["review"]["failed_stage"], "rules")
        self.assertEqual(report["stages"]["free"]["calls"], 0)

class CommandLine(unittest.TestCase):
    def test_run_records_raw_input_and_report_locally(self):
        import subprocess
        import sys
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            root = Path(directory)
            log = "req=r event=request_end outcome=ok"
            path = root / "input.log"
            path.write_text(log, encoding="utf-8")
            proc = subprocess.run([
                sys.executable, str(ROOT / "harness.py"), "run", "--request-id", "r",
                "--log", str(path), "--records", str(root / "records"),
            ], capture_output=True, check=True)
            report = json.loads(proc.stdout)
            self.assertEqual(report["result"]["status"], "OK")
            records = list((root / "records").glob("*.json"))
            self.assertEqual(len(records), 1)
            record = json.loads(records[0].read_bytes())
            self.assertEqual(record["input"]["log"], log)
            self.assertEqual(record["report"], report)

    def test_eval_and_input_size_limit(self):
        import subprocess
        import sys
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = [sys.executable, str(ROOT / "harness.py")]
            proc = subprocess.run(base + ["eval", "--records", directory],
                                  capture_output=True, check=True)
            self.assertEqual(json.loads(proc.stdout)["passed"], 12)
            path = root / "large.log"
            path.write_bytes(b"x" * (256 * 1024 + 1))
            proc = subprocess.run(base + [
                "run", "--request-id", "r", "--log", str(path), "--records", directory,
            ], capture_output=True)
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(json.loads(proc.stdout)["error"], "input_limit")
