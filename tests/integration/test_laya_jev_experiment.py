import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from examples import laya_jev_experiment as experiment
from tests.support.gateway_fixture_env import setUpModule


class ExperimentTest(unittest.TestCase):
    def test_only_low_confidence_uses_jev(self):
        for reason in ("laya", "no_choice", "timeout", "ImportError"):
            with self.subTest(reason=reason), patch.object(
                experiment, "select_worker", return_value=("qwen3.5:4b", {"failure": reason})
            ), patch.object(experiment, "work"):
                jev = Mock()
                attempt = experiment.run_case("B", {}, {}, None, jev)
                self.assertEqual(attempt["assignment"], "existing")
                jev.assert_not_called()

    def test_jev_success_executes_selected_path_and_failure_runs_existing_worker(self):
        route = {"failure": "below_confidence"}
        with patch.object(experiment, "select_worker", return_value=("qwen3.5:4b", route)), \
             patch.object(experiment, "execute_choice", return_value={"failure": None}) as execute, \
             patch.object(experiment, "work") as existing:
            for choice in ("rules", "local_model"):
                attempt = experiment.run_case("B", {}, {}, None, Mock(return_value={"choice": choice}))
                self.assertEqual(attempt["assignment"], choice)
                self.assertEqual(execute.call_args.args[0], choice)
            existing.assert_not_called()
            attempt = experiment.run_case("B", {}, {}, None, Mock(return_value={"failure": "http_429"}))
            self.assertEqual(attempt["assignment"], "existing")
            existing.assert_called_once()

    def test_failed_selected_execution_falls_back(self):
        failed = {"failure": "local_model_ineligible:no_end"}
        with patch.object(experiment, "select_worker", return_value=(
            "qwen3.5:4b", {"failure": "below_confidence"}
        )), patch.object(experiment, "execute_choice", return_value=failed), \
             patch.object(experiment, "work") as existing:
            attempt = experiment.run_case("B", {}, {}, None, Mock(return_value={"choice": "local_model"}))
        self.assertEqual(attempt["failed_execution"], failed)
        self.assertEqual(attempt["assignment"], "existing")
        existing.assert_called_once()

    def test_local_model_with_no_end_record_does_not_call_ollama(self):
        request = {"log": "req=req-1 event=request_start", "request_id": "req-1", "format": "kv"}
        with patch.object(experiment, "ask_ollama") as ollama:
            outcome = experiment.execute_choice("local_model", request, "qwen3.5:4b")
        self.assertEqual(outcome["failure"], "local_model_ineligible:no_end")
        ollama.assert_not_called()

    def test_malformed_choice_is_a_recorded_failure(self):
        with patch.object(experiment, "HTTPSConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({
                "model": experiment.JEV_MODEL,
                "answers": {"route": {
                    "type": "choice", "choice": "rules", "confidence": 0.7,
                    "probabilities": ["rules", "local_model"],
                }},
                "usage": {"cost": 0, "opencode": {"billing_source": "free"}},
            }).encode()
            attempt = experiment.ask_jev({}, {"criteria": "synthetic"})
        self.assertEqual(attempt["failure"], "invalid_choice")

    def test_matching_fields_do_not_complete_artifact_that_needs_review(self):
        expected = {"status": "UNKNOWN", "evidence_lines": [3], "abstain": True}
        scores = experiment.score({
            "execution": {"exit": "0", "failure": None,
                          "artifact": {"result": expected, "needs_review": True}},
        }, expected)
        self.assertTrue(scores["status"])
        self.assertFalse(scores["complete_match"])

    def test_shadow_requires_zero_experiment_calls(self):
        for jev_result in (None, {"failure": "http_429"}):
            with self.subTest(jev_result=jev_result), TemporaryDirectory() as directory:
                output = Path(directory) / "run"
                with patch.object(sys, "argv", ["experiment", str(output), "--use-jev"]), \
                     patch.object(experiment, "select_worker", return_value=("qwen3.5:4b", {})), \
                     patch.object(experiment, "run_case", return_value={
                         "laya": {}, "assignment": "existing", "jev": jev_result,
                         "execution": {"artifact": {}, "failure": None},
                     }), patch.object(experiment, "ask_jev", return_value={}) as shadow, \
                     patch("builtins.print"):
                    experiment.main()
                self.assertEqual(shadow.call_count, 12 if jev_result is None else 0)
