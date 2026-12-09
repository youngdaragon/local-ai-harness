import json
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from local_ai_harness.dispatch import runner as dispatch
from local_ai_harness import log_analysis as harness
from local_ai_harness.cli import main as harness_main
from tests.support import ROOT, SUPPORT
from tests.support.gateway_fixture_env import setUpModule
from tests.support.reviewers import run_fake_reviewers


class Dispatch(unittest.TestCase):
    def test_router_receives_generalized_evaluation_descriptions(self):
        with patch.object(dispatch, "invoke", return_value=("0", {}, 1)) as invoke:
            dispatch.select_worker({}, [])
        candidates = invoke.call_args.args[1]["candidates"]
        self.assertEqual(set(candidates), {"qwen3.5:4b", "gemma3:1b"})
        for model, scores in (("qwen3.5:4b", ("8/8", "3/12")),
                              ("gemma3:1b", ("7/8", "0/12", "806 MB"))):
            self.assertIn("unpublished raw log evaluation", candidates[model])
            for score in scores:
                self.assertIn(score, candidates[model])

    def dispatch(self, directory, *args):
        if "--reviewers" in args:
            # Fake reviewer scripts run only in-process, where the bundled-adapter check is skipped.
            run_fake_reviewers(self)
            stdout = StringIO()
            with patch.object(sys, "argv", ["harness.py", "dispatch", "--job", str(Path(directory) / "job.json"),
                                            *args]), \
                    patch.dict(os.environ, {"DISPATCH_TEST_SECRET": "do not forward"}), redirect_stdout(stdout):
                code = harness_main()
            return code, json.loads(stdout.getvalue())
        command = [sys.executable, str(ROOT / "harness.py"), "dispatch",
                   "--job", str(Path(directory) / "job.json"), *args]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=90,
                                   env={**os.environ, "DISPATCH_TEST_SECRET": "do not forward"})
        self.assertTrue(completed.stdout, completed.stderr)
        return completed.returncode, json.loads(completed.stdout)

    def log_args(self, directory):
        path = Path(directory) / "input.log"
        path.write_text("req=demo-1 event=request_start\n\n"
                        "req=demo-1 event=request_end outcome=failed error=RATE_LIMITED\n")
        return ("--request-id", "demo-1", "--log", str(path))

    def test_worker_result_is_recovered_when_no_reviewer_is_available(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.log_args(directory)
            code, report = self.dispatch(directory, *args)
            self.assertEqual(code, 2)
            self.assertEqual(report["status"], "awaiting_approval")
            self.assertEqual(report["worker"]["artifact"]["result"]["evidence_lines"], [3])
            self.assertEqual(self.dispatch(directory, *args), (code, report))

    def test_jev_opt_in_through_cli(self):
        invoke = dispatch.invoke
        for scenario in ("off", "resume_off", "high", "laya_error", "rules", "local_model",
                         "http_error", "paid_response", "invalid_choice", "local_failure"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                args = self.log_args(directory)
                job_path = Path(directory) / "job.json"
                workers = []

                def route_or_run(command, *args, **kwargs):
                    if "local_ai_harness.providers.route_laya" in command:
                        if scenario == "laya_error":
                            return "timeout", {}, 1
                        model = next(iter(args[0]["candidates"]))
                        return "0", {"selected": model, "confidence": 0.8 if scenario == "high" else 0.4}, 1
                    workers.append(command)
                    return invoke(command, *args, **kwargs)

                def cli(*args):
                    stdout = StringIO()
                    with patch.object(sys, "argv", ["harness.py", "dispatch", "--job",
                                                    str(job_path), *args]), redirect_stdout(stdout):
                        self.assertEqual(harness_main(), 2)
                    return json.loads(stdout.getvalue())

                choice = "local_model" if scenario == "local_failure" else scenario

                def verify_with_ollama(*args):
                    saved = json.loads(job_path.read_text())
                    self.assertEqual(saved["status"], "dispatching")
                    self.assertEqual(saved["routing"][-1]["jev"]["choice"], "local_model")
                    verified = scenario == "local_model"
                    return harness.stage("verified" if verified else "timeout", calls=1), verified

                answer = {
                    "model": "jev-1.13-free",
                    "usage": {"cost": 0, "opencode": {
                        "billing_source": "paid" if scenario == "paid_response" else "free"}},
                    "answers": {"route": {"type": "choice", "choice": choice, "confidence": 1,
                                          "probabilities": {"rules": int(choice == "rules"),
                                                            "local_model": int(choice != "rules")}}},
                }
                with patch.object(dispatch, "invoke", side_effect=route_or_run), \
                        patch("local_ai_harness.providers.route_jev.HTTPSConnection") as https, \
                        patch.object(harness, "ask_ollama", side_effect=verify_with_ollama) as ollama:
                    connection = https.return_value.__enter__.return_value
                    response = connection.getresponse.return_value
                    response.status = 429 if scenario == "http_error" else 200
                    response.read.return_value = json.dumps(answer).encode()
                    if scenario == "resume_off":
                        cli(*args)
                        saved = json.loads(job_path.read_text())
                        saved.update(status="dispatching", worker=None)
                        job_path.write_text(json.dumps(saved))
                        https.reset_mock()
                        workers.clear()
                        report = cli("--resume")
                    else:
                        flag = () if scenario == "off" else ("--use-jev",)
                        report = cli(*args, *flag)

                    expected_call = scenario not in ("off", "resume_off", "high", "laya_error")
                    self.assertEqual(connection.request.call_count, int(expected_call))
                    if expected_call:
                        https.assert_called_once_with("opencode.ai", timeout=12)
                        method, url, body, headers = connection.request.call_args.args
                        self.assertEqual((method, url), ("POST", "/inference/systemone/v1/systemone"))
                        self.assertEqual(headers, {"Content-Type": "application/json"})
                        self.assertEqual(json.loads(body)["model"], "jev-1.13-free")
                        self.assertNotIn("demo-1", body)
                        self.assertNotIn("RATE_LIMITED", body)
                    self.assertEqual(len(workers), int(scenario not in ("rules", "local_model")))
                    self.assertEqual(ollama.call_count, int(scenario in ("local_model", "local_failure")))
                    self.assertEqual(report["worker"]["artifact"]["result"],
                                     {"status": "RATE_LIMITED", "evidence_lines": [3], "abstain": False})
                    failures = {"http_error": "http_429", "paid_response": "unexpected_model_or_billing",
                                "invalid_choice": "invalid_choice", "local_failure": "timeout"}
                    if expected_call:
                        saved = json.loads(job_path.read_text())
                        self.assertIs(saved["jev_attempted"], True)
                        jev = saved["routing"][-1]["jev"]
                        if scenario in failures:
                            key = "execution_failure" if scenario == "local_failure" else "failure"
                            self.assertEqual(jev[key], failures[scenario])
                        else:
                            self.assertEqual(jev["choice"], scenario)
                        saved.update(status="dispatching", worker=None)
                        job_path.write_text(json.dumps(saved))
                        cli("--resume", "--use-jev")
                        connection.request.assert_called_once()

    def reviewers(self, directory, *entries):
        path = Path(directory) / "reviewers.json"
        path.write_text(json.dumps([
            {"provider": name, "argv": [sys.executable,
                                        str(SUPPORT / "dispatch_reviewer.py"), outcome]}
            for name, outcome in entries
        ]))
        return ("--reviewers", str(path))

    def test_rules_finalized_log_reports_revision_cannot_change_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.log_args(directory)
            reviewers = self.reviewers(directory, ("grok", "quota"), ("opencode", "revise"),
                                       ("copilot", "approved"))
            code, job = self.dispatch(directory, *args, *reviewers)
            self.assertEqual(code, 2)
            self.assertEqual(job["reason"], "log_rules_final")
            self.assertEqual([entry["outcome"] for entry in job["reviews"]],
                             ["quota", "revise"])
            self.assertEqual(len(job["worker_history"]), 1)
            self.assertEqual(job["revision"], "check evidence again")
            self.assertEqual(self.dispatch(directory, "--resume", *reviewers), (code, job))

    def test_pending_job_can_resume_with_another_provider_without_repeating_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.log_args(directory)
            first = self.reviewers(directory, ("opencode", "quota"))
            code, job = self.dispatch(directory, *args, *first)
            self.assertEqual(code, 2)
            second = self.reviewers(directory, ("opencode", "approved"), ("copilot", "approved"))
            code, approved = self.dispatch(directory, "--resume", *second)
            self.assertEqual(code, 0)
            self.assertEqual(approved["worker_history"], job["worker_history"])
            self.assertEqual([entry["provider"] for entry in approved["reviews"]],
                             ["opencode", "copilot"])


    def test_explicit_retry_of_unavailable_provider_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.log_args(directory)
            reviewers = self.reviewers(directory, ("opencode", "quota"))
            self.assertEqual(self.dispatch(directory, *args, *reviewers)[0], 2)
            code, job = self.dispatch(directory, "--resume", "--retry-unavailable", *reviewers)
            self.assertEqual(code, 2)
            self.assertEqual([entry["outcome"] for entry in job["reviews"]], ["quota", "quota"])
            self.assertEqual(self.dispatch(directory, "--resume", "--retry-unavailable", *reviewers),
                             (code, job))

    def test_invalid_retry_reports_json(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(self.dispatch(directory, "--retry-unavailable"),
                             (1, {"error": "retry_requires_resume"}))

    def test_invalid_job_reports_json(self):
        with tempfile.TemporaryDirectory() as directory:
            state = dict(request={"log": "", "format": "kv", "request_id": "demo-1"},
                         criteria="", status="pending", worker=None, workers=[],
                         worker_history=[], routing=[], reviews=[], revision=None, reason=None)
            for data in ("{}", "{", json.dumps({**state, "request": {}}),
                         json.dumps({**state, "workers": None}),
                         json.dumps({**state, "worker": {}}),
                         json.dumps({**state, "reviews": [{}]}),
                         json.dumps({**state, "status": "invented"})):
                with self.subTest(data=data):
                    (Path(directory) / "job.json").write_text(data)
                    self.assertEqual(self.dispatch(directory, "--resume"),
                                     (1, {"error": "invalid_job"}))

    def test_resume_approved_log_job_created_before_task_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = {"model": "qwen3.5:4b", "exit": "0", "artifact": {
                "result": {"status": "OK", "evidence_lines": [1], "abstain": False},
                "needs_review": False,
            }}
            saved = {"request": {"request_id": "r", "log": "req=r event=request_end outcome=ok", "format": "kv"},
                     "criteria": "Use matching request_end records", "status": "approved",
                     "worker": worker, "workers": [worker["model"]], "worker_history": [worker],
                     "routing": [{"reason": "laya"}], "reviews": [], "revision": None, "reason": None}
            path = Path(directory) / "job.json"
            raw = json.dumps(saved)
            path.write_text(raw, encoding="utf-8")
            code, report = self.dispatch(directory, "--resume")
            self.assertEqual(code, 0)
            self.assertEqual(report["worker"], worker)
            self.assertEqual(path.read_text(encoding="utf-8"), raw)

    def test_resume_interrupted_worker_uses_remaining_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            self.dispatch(directory, *self.log_args(directory))
            path = Path(directory) / "job.json"
            job = json.loads(path.read_text())
            job.update(status="dispatching", worker=None, worker_history=[])
            path.write_text(json.dumps(job))
            _, recovered = self.dispatch(directory, "--resume")
            self.assertEqual(recovered["reason"], "no_free_review")
            self.assertEqual(len(recovered["worker_history"]), 1)
            self.assertEqual(len(set(recovered["workers"])), 2)
            persisted = json.loads(path.read_text())
            persisted.update(status="dispatching", revision="verify line numbers")
            path.write_text(json.dumps(persisted))
            _, exhausted = self.dispatch(directory, "--resume")
            self.assertEqual(exhausted["reason"], "revision_limit")
            self.assertEqual(exhausted["revision"], "verify line numbers")
