import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from local_ai_harness.providers import context
from local_ai_harness.providers.transports import UpstreamFailure, local_json
from tests.support.fake_ollama import FakeOllama

MODEL = "gemma4:12b"


def show(serving=32768, model_max=262144):
    return {"serving_context_length": serving, "model_info": {"gemma4.context_length": model_max}}


class Escalation(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.traces = Path(directory.name)
        env = patch.dict(os.environ, {"HARNESS_GATEWAY_TRACES": directory.name})
        env.start()
        self.addCleanup(env.stop)
        self.show = show()
        self.ollama = FakeOllama(self, reply=lambda path, body: self.show)
        context._CAPS.clear()
        self.addCleanup(context._CAPS.clear)
        self.sizes = []

    def call(self, failures=()):
        failures = list(failures)

        def call(num_ctx):
            self.sizes.append(num_ctx)
            return ("answer", failures.pop(0)) if failures else ("answer", None)
        return call

    def run_with(self, text, base=4096, predict=256, failures=()):
        return context.run(MODEL, base, text, predict, port=self.ollama.port, role="flag injection",
                           call=self.call(failures))

    def records(self):
        path = self.traces / "context.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    def test_an_input_that_fits_uses_the_task_value_without_asking_the_server(self):
        result = self.run_with("x" * 3000)
        self.assertEqual(result, ("answer", None, None))
        self.assertEqual(self.sizes, [4096])
        self.assertEqual(self.ollama.calls, [])
        self.assertEqual(self.records(), [])

    def test_a_longer_input_is_raised_by_doubling_and_recorded(self):
        result = self.run_with("x" * 6000)
        record = {"role": "flag injection", "model": MODEL, "from": 4096, "to": 8192, "reason": "estimate"}
        self.assertEqual(result, ("answer", None, record))
        self.assertEqual(self.sizes, [8192])
        self.assertEqual(self.records(), [record])

    def test_a_server_refusal_raises_one_step_and_retries(self):
        result = self.run_with("x" * 100, failures=[context.OVERFLOW])
        self.assertEqual(self.sizes, [4096, 8192])
        self.assertEqual(result[1], None)
        self.assertEqual(result[2]["reason"], "server_overflow")
        self.assertEqual(result[2]["to"], 8192)

    def test_refusals_up_to_the_cap_hold_without_cutting(self):
        self.show = show(serving=16384)
        result = self.run_with("x" * 100, failures=[context.OVERFLOW] * 10)
        self.assertEqual(self.sizes, [4096, 8192, 16384])
        self.assertEqual(result[:2], (None, context.LIMIT))
        self.assertEqual(self.records()[-1]["reason"], "context_limit")

    def test_an_input_over_the_cap_holds_without_a_call(self):
        result = self.run_with("x" * 40000)
        self.assertEqual(result[:2], (None, context.LIMIT))
        self.assertEqual(self.sizes, [])

    def test_the_cap_is_the_smaller_of_server_and_model_values(self):
        self.show = show(serving=262144, model_max=40960)
        self.assertEqual(self.run_with("x" * 39000)[2]["to"], 40960)
        self.assertEqual(self.sizes, [40960])

    def test_an_unknown_cap_holds(self):
        self.show = {"model_info": {}}
        result = self.run_with("x" * 6000)
        self.assertEqual(result[:2], (None, context.LIMIT))
        self.assertEqual(self.sizes, [])

    def test_a_failure_other_than_overflow_is_returned_as_is(self):
        result = self.run_with("x", failures=["timeout"])
        self.assertEqual(result, ("answer", "timeout", None))
        self.assertEqual(self.sizes, [4096])


class Transport(unittest.TestCase):
    def test_a_context_length_refusal_is_named_overflow(self):
        ollama = FakeOllama(self, reply=lambda path, body: (400, {
            "error": "the input length exceeds the context length"}))
        with self.assertRaisesRegex(UpstreamFailure, "^context_overflow$"):
            local_json("POST", ollama.port, "/api/chat", b"{}")

    def test_another_bad_request_keeps_its_status(self):
        ollama = FakeOllama(self, reply=lambda path, body: (400, {"error": "invalid format"}))
        with self.assertRaisesRegex(UpstreamFailure, "^http_400$"):
            local_json("POST", ollama.port, "/api/chat", b"{}")


if __name__ == "__main__":
    unittest.main()
