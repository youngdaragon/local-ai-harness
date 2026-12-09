import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from local_ai_harness import log_analysis
from local_ai_harness.dispatch import runner
from tests.support import ROOT
from tests.support.gateway_fixture_env import setUpModule
from tests.support.reviewers import run_fake_reviewers


def adapter_config(directory, code, events):
    adapter = Path(directory) / "adapter.py"
    stream = "\n".join(map(json.dumps, events)).encode()
    adapter.write_text(
        f"import json, sys\n"
        f"from unittest.mock import patch\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"from local_ai_harness.providers import review_opencode as adapter\n"
        f"with patch.object(adapter, 'run_bounded', return_value=({code!r}, {stream!r})):\n"
        f"    print(json.dumps(adapter.review('unused', json.load(sys.stdin), True)))\n",
        encoding="utf-8",
    )
    return {"provider": "opencode", "argv": [sys.executable, str(adapter)]}


class ProviderObservation(unittest.TestCase):
    def setUp(self):
        run_fake_reviewers(self)

    LOG = '{"req":"r","event":"request_end","result":{"outcome":"ok"}}'

    def test_dispatch_persists_only_observed_quota_metadata_and_times_manual_retry(self):
        error = {"type": "error", "messageID": "msg_quota", "timestamp": 1760000000000,
                 "error": {"name": "APIError", "data": {
            "statusCode": 429, "message": "Rate limit for PRIVATE_MESSAGE",
            "responseHeaders": {"Retry-After": "25", "authorization": "PRIVATE_HEADER"},
            "responseBody": "PRIVATE_BODY",
        }}}
        with TemporaryDirectory() as directory:
            path = Path(directory)
            config = adapter_config(path, "1", [error, error])
            reviewers = path / "reviewers.json"
            reviewers.write_text(json.dumps([config]), encoding="utf-8")
            log = path / "input.log"
            log.write_text("req=r event=request_end outcome=ok\n", encoding="utf-8")
            job = path / "job.json"

            self.assertEqual(runner.dispatch(job=job, log=log, request_id="r", reviewers=reviewers).exit_code, 2)
            self.assertEqual(runner.dispatch(job=job, resume=True, retry_unavailable=True,
                                             reviewers=reviewers).exit_code, 2)
            raw = job.read_text(encoding="utf-8")
            self.assertNotIn("PRIVATE_", raw)
            report = json.loads(raw)
            self.assertEqual(report["worker"]["artifact"]["result"]["status"], "OK")
            self.assertEqual(report["status"], "awaiting_approval")
            first, retry = report["reviews"]
            self.assertEqual(first["outcome"], "quota")
            observation = first.get("provider_observation")
            self.assertEqual(observation, {
                "model": "opencode/deepseek-v4.1-flash-free", "model_source": "requested",
                "errors": [{"kind": "provider_rate_limit", "http_status": 429,
                            "retry_after_ms": 25000, "retry_at_ms": None}],
                "input_tokens": None, "output_tokens": None,
            })
            self.assertEqual(retry["provider_observation"], observation)
            self.assertRegex(retry["retry_started_at"], r"^\d{4}-\d{2}-\d{2}T.*\+00:00$")
            self.assertNotIn("retry_started_at", first)

    def test_log_review_keeps_explicit_zero_and_counts_distinct_steps_once(self):
        first = {"type": "step_finish", "timestamp": 123, "part": {
            "id": "prt_1", "tokens": {"input": 8, "output": 0, "extra": "PRIVATE_TOKEN_METADATA"},
        }}
        replay = {**first, "timestamp": 124}
        second = {"type": "step_finish", "timestamp": 125, "part": {
            "id": "prt_2", "tokens": {"input": 8, "output": False},
        }}
        verdict = {"type": "text", "part": {"text": '{"decision":"OK","evidence_lines":[1]}'}}
        with TemporaryDirectory() as directory:
            config = adapter_config(directory, "0", [first, replay, second, verdict])
            report = log_analysis.assess(self.LOG, "r", "jsonl", model="unavailable", free_config=config)

        self.assertFalse(report["needs_review"])
        self.assertEqual(report["stages"]["free"]["reason"], "verified")
        self.assertEqual(report["stages"]["free"].get("provider_observation"), {
            "model": "opencode/deepseek-v4.1-flash-free", "model_source": "requested", "errors": [],
            "input_tokens": 16, "output_tokens": 0,
        })
        self.assertNotIn("PRIVATE_", json.dumps(report))

    def test_timeout_without_provider_error_or_usage_keeps_both_unavailable(self):
        with TemporaryDirectory() as directory:
            config = adapter_config(directory, "timeout", [])
            report = log_analysis.assess(self.LOG, "r", "jsonl", model="unavailable", free_config=config)
        free = report["stages"]["free"]
        self.assertEqual(free.get("reason"), "denied")
        self.assertEqual(free.get("provider_observation"), {
            "model": "opencode/deepseek-v4.1-flash-free", "model_source": "requested", "errors": [],
            "input_tokens": None, "output_tokens": None,
        })

    def test_equal_anonymous_steps_are_not_assumed_to_be_replays(self):
        step = {"type": "step_finish", "timestamp": 123, "part": {"tokens": {"input": 8, "output": 0}}}
        with TemporaryDirectory() as directory:
            config = adapter_config(directory, "timeout", [step, step])
            report = log_analysis.assess(self.LOG, "r", "jsonl", model="unavailable", free_config=config)
        observation = report["stages"]["free"]["provider_observation"]
        self.assertEqual((observation["input_tokens"], observation["output_tokens"]), (16, 0))

    def test_unstructured_error_cannot_be_overridden_by_a_verdict(self):
        error = {"type": "error", "error": "PRIVATE_TEXT"}
        verdict = {"type": "text", "part": {"text": '{"decision":"OK","evidence_lines":[1]}'}}
        with TemporaryDirectory() as directory:
            config = adapter_config(directory, "0", [error, error, verdict])
            report = log_analysis.assess(self.LOG, "r", "jsonl", model="unavailable", free_config=config)
        self.assertTrue(report["needs_review"])
        self.assertEqual(len(report["stages"]["free"]["provider_observation"]["errors"]), 2)
        self.assertNotIn("PRIVATE_", json.dumps(report))

    def test_provider_status_takes_precedence_over_body_and_keeps_later_usage(self):
        error = {"type": "error", "error": {"name": "APIError", "data": {
            "statusCode": 403, "responseBody": "quota for PRIVATE_BODY",
            "responseHeaders": {"retry-after": "invalid", "retry-after-ms": "0"},
        }}}
        usage = {"type": "step_finish", "part": {"id": "prt_1", "tokens": {"output": 3}}}
        with TemporaryDirectory() as directory:
            config = adapter_config(directory, "1", [error, usage])
            report = log_analysis.assess(self.LOG, "r", "jsonl", model="unavailable", free_config=config)
        free = report["stages"]["free"]
        self.assertTrue(report["needs_review"])
        self.assertEqual(free["reason"], "auth_required")
        self.assertEqual(free["provider_observation"]["errors"], [{
            "kind": "provider_auth", "http_status": 403, "retry_after_ms": 0, "retry_at_ms": None,
        }])
        self.assertIsNone(free["provider_observation"]["input_tokens"])
        self.assertEqual(free["provider_observation"]["output_tokens"], 3)
        self.assertNotIn("PRIVATE_", json.dumps(report))

    def test_opencode_v2_auth_event_reports_top_level_status(self):
        error = {"type": "error", "error": {"type": "provider.auth", "status": 401,
                "message": "unauthorized PRIVATE_MESSAGE", "response": {"body": "PRIVATE_BODY"}}}
        with TemporaryDirectory() as directory:
            config = adapter_config(directory, "1", [error])
            report = log_analysis.assess(self.LOG, "r", "jsonl", model="unavailable", free_config=config)
        free = report["stages"]["free"]
        self.assertEqual(free["reason"], "auth_required")
        self.assertEqual(free["provider_observation"]["errors"], [{
            "kind": "provider_auth", "http_status": 401, "retry_after_ms": None, "retry_at_ms": None,
        }])
        self.assertNotIn("PRIVATE_", json.dumps(report))

    def test_opencode_v2_provider_retries_survive_harness_timeout(self):
        retry = {"type": "retry", "timestamp": 1760000000000, "messageID": "msg_1",
                 "attempt": 1, "nextRetryAt": 1760000000300, "error": {
            "type": "provider.rate_limit", "status": 429, "retryAfterMs": 0,
            "message": "PRIVATE_RATE_LIMIT", "response": {"body": "PRIVATE_BODY"},
        }}
        with TemporaryDirectory() as directory:
            replay = {**retry, "timestamp": 1760000000001}
            config = adapter_config(directory, "timeout", [retry, replay, {**retry, "attempt": 2}])
            report = log_analysis.assess(self.LOG, "r", "jsonl", model="unavailable", free_config=config)
        free = report["stages"]["free"]
        self.assertTrue(report["needs_review"])
        self.assertEqual(free["reason"], "denied")
        self.assertEqual(free["provider_observation"]["errors"], [{
            "kind": "provider_rate_limit", "http_status": 429,
            "retry_after_ms": 0, "retry_at_ms": 1760000000300,
        }] * 2)
        self.assertNotIn("PRIVATE_", json.dumps(report))

    def test_success_after_provider_retry_keeps_verified_completion(self):
        retry = {"type": "retry", "timestamp": 1760000000000, "error": {
            "type": "provider.rate_limit", "status": 429, "retryAfterMs": 500,
        }}
        verdict = {"type": "text", "part": {"text": '{"decision":"OK","evidence_lines":[1]}'}}
        with TemporaryDirectory() as directory:
            config = adapter_config(directory, "0", [retry, verdict])
            report = log_analysis.assess(self.LOG, "r", "jsonl", model="unavailable", free_config=config)
        self.assertFalse(report["needs_review"])
        free = report["stages"]["free"]
        self.assertEqual(free["reason"], "verified")
        self.assertEqual(free["provider_observation"]["errors"], [{
            "kind": "provider_rate_limit", "http_status": 429, "retry_after_ms": 500, "retry_at_ms": None,
        }])

    def test_resume_legacy_review_projects_usage_without_exposing_raw_response(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            log = path / "input.log"
            log.write_text("req=r event=request_end outcome=ok\n", encoding="utf-8")
            job = path / "job.json"
            self.assertEqual(runner.dispatch(job=job, log=log, request_id="r").exit_code, 2)
            initial = json.loads(job.read_text(encoding="utf-8"))
            initial.update(status="approved", reason=None, reviews=[{
                "provider": "opencode", "worker": initial["worker"]["model"], "outcome": "approved",
                "response": {"outcome": "approved", "model": "local-review/gemma4:12b",
                             "token_steps": [{"input": 40, "output": 0, "metadata": "PRIVATE_TOKENS"}],
                             "arbitrary": "PRIVATE_RESPONSE"},
            }])
            runner.write_job(job, initial)
            result = runner.dispatch(job=job, resume=True)
            self.assertEqual(result.exit_code, 0)
            review = result.payload["reviews"][0]
            self.assertNotIn("PRIVATE_", json.dumps(review))
            self.assertEqual(review.get("provider_observation"), {
                "model": "local-review/gemma4:12b", "errors": [],
                "input_tokens": 40, "output_tokens": 0,
            })
