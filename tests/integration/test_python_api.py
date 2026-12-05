"""Public Python and process interfaces share the same result and records."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.support import ROOT


class LogAPI(unittest.TestCase):
    def test_inspect_log_retains_exact_evidence_when_a_named_source_is_missing(self):
        from local_ai_harness.api import inspect_log
        from local_ai_harness.log_analysis import read_local

        with TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "service.log"
            log.write_text("status=PARTIAL\nservice=orders pending=1 accepted=0\n"
                           "req=synthetic-b event=request_end outcome=failed error=UPSTREAM_LIMIT\n",
                           encoding="utf-8")
            expected_source = root / "expected" / "order_policy.py"
            substitute = root / "order_policy.py"
            substitute.write_text("unrelated evidence", encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, str(ROOT / "harness.py"), "inspect-log", "--log", str(log),
                 "--source", str(expected_source.relative_to(root))],
                cwd=root, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(completed.stderr, "")
            self.assertEqual(completed.returncode, 2)
            with patch.object(Path, "iterdir", side_effect=AssertionError("searches sibling paths")), \
                 patch("local_ai_harness.log_analysis.read_local", wraps=read_local) as opened:
                result = inspect_log(log=log, source=expected_source)
            self.assertEqual([call.args[0] for call in opened.call_args_list], [log])
            actual = result.payload
            self.assertEqual(actual, json.loads(completed.stdout))
            self.assertEqual(actual["source"], {"path": str(expected_source), "status": "missing"})
            self.assertEqual((result.exit_code, actual["status"], actual["model_calls"]), (2, "blocked", 0))
            self.assertEqual(actual["result"]["observations"][2]["fields"]["error"], "UPSTREAM_LIMIT")
            self.assertEqual(actual["result"]["uncertainty"], ["causality_not_assessed"])
            self.assertNotIn("unrelated evidence", completed.stdout)

            present = inspect_log(log=log, source=substitute)
            self.assertEqual(present.payload["source"], {"path": str(substitute), "status": "present"})
            self.assertEqual(present.exit_code, 0)
            self.assertEqual(present.payload["result"], actual["result"])
            self.assertNotIn("status", present.payload)
            self.assertEqual(result.status, "hold")

            invalid_log = inspect_log(log=root / "absent.log", source=expected_source)
            self.assertEqual(invalid_log.payload, {
                "error": "unreadable_input", "source": actual["source"], "status": "blocked",
            })
            self.assertEqual(invalid_log.exit_code, 1)
            unavailable_log = inspect_log(log=root / "absent.log", source=substitute)
            self.assertEqual(unavailable_log.payload, {"error": "unreadable_input", "source": present.payload["source"]})
            malformed_path = inspect_log(log=log, source=root / "bad\x00path")
            self.assertEqual((malformed_path.exit_code, malformed_path.payload["source"]["status"]),
                             (2, "stat_failed"))
            directory_source = inspect_log(log=log, source=root)
            self.assertEqual((directory_source.exit_code, directory_source.payload["source"]["status"]),
                             (2, "not_file"))

            stat = Path.stat

            def stat_with_denied_source(path, *args, **kwargs):
                if path == expected_source:
                    raise PermissionError
                return stat(path, *args, **kwargs)

            with patch.object(Path, "stat", stat_with_denied_source):
                unavailable = inspect_log(log=log, source=expected_source)
            self.assertEqual((unavailable.exit_code, unavailable.payload["source"]["status"]),
                             (2, "stat_failed"))

    def test_inspect_log_preserves_observations_without_inferring_causality(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.log"
            original = (b"pipeline=ingest status=PARTIAL skipped=8\r\n"
                        b"\r\n"
                        b"service=orders planned=1 pending=1 accepted=0\r\n"
                        b"event=request_end outcome=failed\r\n"
                        b"2026-12-04 waiting for an update\r\n")
            source.write_bytes(original)
            cli = subprocess.run(
                [sys.executable, str(ROOT / "harness.py"), "inspect-log", "--log", str(source)],
                cwd=root, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(cli.returncode, 2, cli.stderr)
            self.assertEqual(cli.stderr, "")

            from local_ai_harness.api import inspect_log
            with patch("local_ai_harness.log_analysis._save_record", side_effect=AssertionError("writes a run record")), \
                 patch("local_ai_harness.providers.gateway.call", side_effect=AssertionError("calls a model")):
                result = inspect_log(log=source)
            self.assertEqual((result.status, result.exit_code), ("hold", 2))
            self.assertEqual(result.payload, json.loads(cli.stdout))
            self.assertEqual(result.payload, {
                "result": {
                    "format": "kv", "line_count": 5,
                    "observations": [
                        {"line": 1, "fields": {"pipeline": "ingest", "status": "PARTIAL", "skipped": "8"}},
                        {"line": 3, "fields": {"service": "orders", "planned": "1", "pending": "1", "accepted": "0"}},
                        {"line": 4, "fields": {"event": "request_end", "outcome": "failed"}},
                        {"line": 5, "text": "2026-12-04 waiting for an update"},
                    ],
                    "gaps": [
                        {"line": 4, "missing_fields": ["req", "error"]},
                        {"line": 5, "reason": "unparsed_line"},
                    ],
                    "uncertainty": ["causality_not_assessed"],
                },
                "model_calls": 0,
            })
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(list(root.iterdir()), [source])

    def test_inspect_log_handles_nested_jsonl_and_empty_input(self):
        from local_ai_harness.api import inspect_log

        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text('{"req":"a","event":"request_end","result":{"outcome":"ok"}}\n'
                            '{"req":"b","event":"request_end","result":{"outcome":"failed"}}\n'
                            '{"event":"request_end","result":[],"outcome":"failed"}\n'
                            'null\n'
                            '{"req":"d","event":"request_end","outcome":"failed","error":"REDACTED"}\n'
                            '{"value":1e400}\n', encoding="utf-8")
            result = inspect_log(log=path, log_format="jsonl")
            self.assertEqual((result.status, result.payload["model_calls"]), ("hold", 0))
            self.assertEqual(result.payload["result"]["gaps"], [
                {"line": 2, "missing_fields": ["result.error"]},
                {"line": 3, "reason": "invalid_result", "missing_fields": ["req"]},
                {"line": 4, "reason": "unparsed_line"},
                {"line": 5, "unavailable_fields": ["error"]},
                {"line": 6, "reason": "unparsed_line"},
            ])
            self.assertEqual(result.payload["result"]["observations"][0]["fields"]["result"], {"outcome": "ok"})
            path.write_text("\n  \n", encoding="utf-8")
            result = inspect_log(log=path, log_format="jsonl")
            self.assertEqual(result.status, "hold")
            self.assertEqual(result.payload["result"]["gaps"], [{"reason": "no_observations"}])

    def test_inspect_log_preserves_kv_result_as_an_ordinary_field(self):
        from local_ai_harness.api import inspect_log

        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.log"
            path.write_text("req=a event=request_end outcome=ok result=recorded\n", encoding="utf-8")
            result = inspect_log(log=path)
            self.assertEqual((result.status, result.payload["result"]["gaps"]), ("ok", []))
            self.assertEqual(result.payload["result"]["observations"][0]["fields"]["result"], "recorded")

    def test_inspect_log_rejects_unsupported_or_unreadable_inputs(self):
        from local_ai_harness.api import inspect_log

        with TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "bad.log"
            file.write_bytes(b"\xff")
            for path, log_format, error in [
                (root / "missing.log", "kv", "unreadable_input"),
                (file, "text", "invalid_format"),
                (file, "kv", "unreadable_or_invalid_input"),
            ]:
                with self.subTest(error=error):
                    result = inspect_log(log=path, log_format=log_format)
                    self.assertEqual((result.status, result.payload), ("error", {"error": error}))
            file.write_bytes(b"x" * (256 * 1024 + 1))
            self.assertEqual(inspect_log(log=file).payload, {"error": "input_limit"})

    def test_log_result_records_and_worker_match_cli(self):
        from local_ai_harness.api import analyze_log
        from local_ai_harness.paths import module_command

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.log"
            source.write_text("req=other event=request_end outcome=ok\n"
                              "req=a event=request_end outcome=failed error=DENIED\n", newline="\n")
            completed = subprocess.run(
                [sys.executable, str(ROOT / "harness.py"), "run", "--log", str(source),
                 "--request-id", "a", "--records", str(root / "cli")],
                check=True, capture_output=True, text=True, timeout=30,
            )
            actual = analyze_log(log=source, request_id="a", records=root / "api")
            self.assertEqual((actual.status, actual.exit_code), ("ok", 0))
            worker = subprocess.run(
                module_command("local_ai_harness.dispatch.worker"),
                input=json.dumps({"criteria": "exact evidence", "task": "log", "request_id": "a",
                                  "format": "kv", "model": "qwen3.5:4b"}),
                cwd=root, check=True, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(actual.payload["result"],
                             {"status": "DENIED", "evidence_lines": [2], "abstain": False})
            reports = [json.loads(completed.stdout), json.loads(worker.stdout), actual.payload]
            for output in reports:
                for stage in output["stages"].values():
                    self.assertEqual(stage["calls"], 0)
                    stage.pop("elapsed_ms")
            self.assertEqual(reports[0], reports[2])
            self.assertEqual(reports[1], reports[2])
            saved = json.loads(next((root / "api").glob("*.json")).read_text())
            self.assertEqual(saved["input"]["log"], source.read_text())
            self.assertEqual(saved["report"]["result"], actual.payload["result"])
            self.assertEqual(len(list((root / "records").glob("*.json"))), 1)

    def test_log_rejects_parser_options_without_creating_records(self):
        from local_ai_harness.api import analyze_log

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for options, error in [
                ({"log_format": "csv"}, "invalid_format"),
                ({"model": "remote-model"}, "invalid_model"),
                ({"ollama_timeout": float("nan")}, "invalid_timeout"),
            ]:
                with self.subTest(options=options):
                    result = analyze_log(log=root / "missing.log", request_id="a",
                                         records=root / "records", **options)
                    self.assertEqual((result.status, result.payload), ("error", {"error": error}))
            self.assertFalse((root / "records").exists())


class WorkloadAPI(unittest.TestCase):
    def test_seven_workloads_match_cli_results_and_call_counts(self):
        from local_ai_harness.api import (
            AssignRequest, DedupRequest, ImpactRequest, MinutesRequest, ReconcileRequest,
            ReportRequest, SearchRequest, run_workload,
        )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, content in {
                "orders.csv": "id,won\nN,120\n",
                "paid.csv": "id,won\nN,19\nN,99\n",
                "names.csv": "id,name\nJ,Nova\nJ,Nova\nK,One\nK,Two\n",
                "rules.json": '{"support":["printer"],"billing":["invoice"]}',
                "config.json": '{"service":{"ttl":9}}',
                "guide.md": "Use service.ttl here",
                "meeting.txt": "Decision: ship. Action: Pat will notify by Tuesday.",
            }.items():
                (root / name).write_text(content)
            cases = [
                (ReconcileRequest(orders=root / "orders.csv", payments=root / "paid.csv"), 0,
                 ["reconcile", "--orders", "orders.csv", "--payments", "paid.csv"]),
                (DedupRequest(input=root / "names.csv", details=True), 2,
                 ["dedup", "--input", "names.csv", "--details"]),
                (AssignRequest(rules=root / "rules.json", text="printer"), 0,
                 ["assign", "--rules", "rules.json", "--text", "printer"]),
                (ReportRequest(input=root / "paid.csv", period="week", reason="approved"), 0,
                 ["report", "--input", "paid.csv", "--period", "week", "--reason", "approved"]),
                (SearchRequest(root=root, term="ttl", glob="*.md"), 0,
                 ["search", "--root", ".", "--term", "ttl", "--glob", "*.md"]),
                (ImpactRequest(config=root / "config.json", key="service.ttl", new="10", root=root), 0,
                 ["impact", "--config", "config.json", "--key", "service.ttl", "--new", "10", "--root", "."]),
                (MinutesRequest(transcript=root / "meeting.txt"), 0,
                 ["minutes", "--transcript", "meeting.txt"]),
            ]
            for request, exit_code, args in cases:
                with self.subTest(command=args[0]):
                    cli = subprocess.run([sys.executable, str(ROOT / "harness.py"), *args],
                                         cwd=root, capture_output=True, text=True, timeout=30)
                    result = run_workload(request=request)
                    self.assertEqual((cli.returncode, result.exit_code), (exit_code, exit_code))
                    self.assertEqual(result.payload, json.loads(cli.stdout))
                    self.assertEqual(result.payload["model_calls"], 0)
                    self.assertEqual(result.status, "ok" if exit_code == 0 else "hold")

    def test_minutes_requires_exactly_one_input_before_reading(self):
        from local_ai_harness.api import MinutesRequest, run_workload

        for request in (
            MinutesRequest(),
            MinutesRequest(audio=Path("missing.wav"), transcript=Path("missing.txt")),
        ):
            with self.subTest(request=request):
                result = run_workload(request=request)
                self.assertEqual(result.status, "error")
                self.assertEqual(result.payload, {"error": "minutes_requires_one_input", "model_calls": 0})


class DispatchAPI(unittest.TestCase):
    def test_job_lock_then_log_resume_matches_cli(self):
        from sqlite3 import connect
        from local_ai_harness.api import dispatch

        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, source = root / "job.json", root / "input.log"
            source.write_text("req=a event=request_end outcome=ok\n")
            held = dispatch(job=job, log=source, request_id="a")
            self.assertEqual((held.status, held.payload["status"]), ("hold", "awaiting_approval"))
            self.assertEqual(held.payload["worker"]["artifact"]["result"]["evidence_lines"], [1])
            original = job.read_bytes()
            source.unlink()
            lock = connect(str(job) + ".lock")
            try:
                lock.execute("BEGIN EXCLUSIVE")
                self.assertEqual(dispatch(job=job, resume=True).payload, {"error": "job_busy"})
                self.assertEqual(job.read_bytes(), original)
            finally:
                lock.close()
            resumed = dispatch(job=job, resume=True)
            cli = subprocess.run([sys.executable, str(ROOT / "harness.py"), "dispatch", "--job",
                                  str(job), "--resume"], capture_output=True, text=True, timeout=30)
            self.assertEqual(resumed, held)
            self.assertEqual((cli.returncode, json.loads(cli.stdout)), (held.exit_code, held.payload))
            self.assertEqual(job.read_bytes(), original)

    def test_rejects_invalid_task_format_and_retry_without_creating_job(self):
        from local_ai_harness.api import dispatch

        with TemporaryDirectory() as directory:
            job = Path(directory) / "job.json"
            for options, error in [
                ({"task": "unsupported"}, "invalid_task"),
                ({"log_format": "csv"}, "invalid_format"),
                ({"retry_unavailable": True}, "retry_requires_resume"),
                ({"task": "vision", "use_jev": True}, "conflicting_task_options"),
            ]:
                with self.subTest(options=options):
                    result = dispatch(job=job, **options)
                    self.assertEqual((result.status, result.payload), ("error", {"error": error}))
            self.assertFalse(job.exists())
            self.assertFalse(job.with_suffix(".json.lock").exists())
