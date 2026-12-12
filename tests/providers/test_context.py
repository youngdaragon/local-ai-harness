import json
import os
import time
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

    def test_the_cap_is_read_from_a_full_size_show_reply(self):
        # gemma4:12b's /api/show reply is about 36 KB (license, template), larger than HTTP_LIMIT.
        self.show = {**show(), "license": "x" * 200_000}
        self.assertEqual(self.run_with("x" * 6000)[2]["to"], 8192)

    def test_a_show_reply_cut_short_holds(self):
        from http.client import IncompleteRead
        with patch.object(context, "local_json", side_effect=IncompleteRead(b"")):
            result = self.run_with("x" * 6000)
        self.assertEqual(result[:2], (None, context.LIMIT))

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
    def test_a_context_refusal_is_named_overflow(self):
        # Texts Ollama 0.40.22 returned for gemma4:12b with and without truncate/shift (measured).
        for error in ("the prompt is longer than the context length currently available to the model; shorten "
                      "the prompt, adjust the context length in settings, or use a model with a longer context length",
                      "request (9691 tokens) exceeds the available context size (4096 tokens), try increasing it",
                      "the input length exceeds the context length"):
            with self.subTest(error):
                ollama = FakeOllama(self, reply=lambda path, body: (400, {"error": error}))
                with self.assertRaisesRegex(UpstreamFailure, "^context_overflow$"):
                    local_json("POST", ollama.port, "/api/chat", b"{}")

    def test_another_bad_request_keeps_its_status(self):
        ollama = FakeOllama(self, reply=lambda path, body: (400, {"error": "invalid format"}))
        with self.assertRaisesRegex(UpstreamFailure, "^http_400$"):
            local_json("POST", ollama.port, "/api/chat", b"{}")


class Callers(unittest.TestCase):
    """The log check and the semantic index keep their value for short input and raise it for long input."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = patch.dict(os.environ, {"HARNESS_GPU_QUEUE": directory.name, "HARNESS_GATEWAY_TRACES": directory.name})
        env.start()
        self.addCleanup(env.stop)
        context._CAPS.clear()
        self.addCleanup(context._CAPS.clear)
        from local_ai_harness.providers.transports import MODELS, TASK_MODELS
        self.ollama = FakeOllama(self, tags=[*MODELS, *TASK_MODELS], reply=self.answer)

    def answer(self, path, body):
        if path == "/api/show":
            return {"serving_context_length": 32768, "model_info": {"x.context_length": 32768}}
        if path == "/api/embed":
            return {"model": body["model"], "embeddings": [[0.5, 0.5] for _ in body["input"]]}
        lines = [record["line_number"] for record in json.loads(body["prompt"].split("Input: ", 1)[1])]
        return {"model": body["model"], "done": True, "done_reason": "stop", "prompt_eval_count": len(body["prompt"]),
                "eval_count": 5, "response": json.dumps({"decision": "OK", "evidence_lines": lines})}

    def sizes(self, path):
        return [body["options"]["num_ctx"] for called, body in self.ollama.calls if called == path]

    def test_an_answer_cut_because_the_prompt_left_too_little_room_is_retried_larger(self):
        from local_ai_harness.dispatch.task_runner import generate

        def reply(path, body):
            if path == "/api/show":
                return self.answer(path, body)
            room = body["options"]["num_ctx"] - 4000
            return {"model": body["model"], "done": True, "done_reason": "stop" if room > 256 else "length",
                    "prompt_eval_count": 4000, "eval_count": min(room, 20), "response": "done"}
        self.ollama.reply = reply
        metrics = {}
        content, failure, _ = generate(self.ollama.port, "gemma4:12b", "generate", {"prompt": "short"}, 256, 4096,
                                       metrics=metrics)
        self.assertEqual((content, failure), ("done", None))
        self.assertEqual(self.sizes("/api/generate"), [4096, 8192])
        self.assertEqual(metrics["context"]["reason"], "server_overflow")

    def test_a_hold_before_any_call_still_fills_the_observation_dispatch_reads(self):
        from local_ai_harness.dispatch.task_runner import generate
        metrics = {}
        content, failure, _ = generate(self.ollama.port, "gemma4:12b", "generate", {"prompt": "x" * 40000}, 256,
                                       4096, metrics=metrics)
        self.assertEqual((content, failure), (None, context.LIMIT))
        self.assertEqual(metrics["provider_observation"]["model"], "gemma4:12b")
        self.assertIsNone(metrics["gpu_queue"])
        self.assertEqual(metrics["calls"], 0)

    def test_a_log_answer_cut_by_too_little_room_is_retried_larger_and_every_attempt_counts(self):
        def reply(path, body):
            if path == "/api/show":
                return self.answer(path, body)
            if body["options"]["num_ctx"] == 1024:
                return {"model": body["model"], "done": True, "done_reason": "length", "prompt_eval_count": 1000,
                        "eval_count": 24, "response": "{"}
            return self.answer(path, body)
        self.ollama.reply = reply
        metrics, verified = self.check_log(3)
        self.assertTrue(verified, metrics)
        self.assertEqual(self.sizes("/api/generate"), [1024, 2048])
        self.assertEqual(metrics["calls"], 2)

    def test_a_long_gpu_wait_before_a_refusal_does_not_stop_the_retry(self):
        from local_ai_harness import log_analysis
        attempts = []

        def once(model, port, timeout, prompt, size, decision, lines):
            attempts.append(timeout)
            if size == 1024:
                time.sleep(0.3)  # The slot wait is budgeted apart from the model timeout.
                return log_analysis.stage(context.OVERFLOW, 300, 1), False
            return log_analysis.stage("verified", 10, 1), True
        with patch.object(log_analysis, "_ask_ollama_once", side_effect=once):
            metrics, verified = log_analysis.ask_ollama("gemma3:1b", self.ollama.port, 0.2, {"records": [[1, "OK"]]},
                                                         "OK", [1])
        self.assertTrue(verified, metrics)
        self.assertEqual(attempts, [0.2, 0.2])

    def test_a_log_hold_after_a_call_leaves_token_counts_unknown(self):
        from local_ai_harness import log_analysis
        with patch.object(log_analysis, "_ask_ollama_once",
                          return_value=(log_analysis.stage(context.OVERFLOW, 5, 1), False)):
            metrics, verified = self.check_log(1)
        self.assertFalse(verified)
        self.assertEqual((metrics["reason"], metrics["calls"], metrics["input_tokens"]), (context.LIMIT, 6, None))

    def check_log(self, count):
        from local_ai_harness.log_analysis import ask_ollama
        lines = list(range(1, count + 1))
        return ask_ollama("gemma3:1b", self.ollama.port, 30, {"records": [[n, "OK"] for n in lines]}, "OK", lines)

    def test_a_short_log_packet_keeps_1024(self):
        metrics, verified = self.check_log(3)
        self.assertTrue(verified, metrics)
        self.assertEqual(self.sizes("/api/generate"), [1024])
        self.assertIsNone(metrics["context"])

    def test_a_long_log_packet_is_raised_and_still_verified(self):
        # The transport takes at most 4,096 bytes for the log check, about 100 records.
        metrics, verified = self.check_log(80)
        self.assertTrue(verified, metrics)
        self.assertEqual(self.sizes("/api/generate"), [4096])
        self.assertEqual(metrics["context"]["from"], 1024)

    def test_short_index_chunks_keep_2048_and_a_long_one_raises_the_batch(self):
        from local_ai_harness import semantic_index
        port = self.ollama.port
        self.assertIsNone(semantic_index.embed(["short", "text"], port=port)[1])
        self.assertIsNone(semantic_index.embed(["short", "x" * 3000], port=port)[1])
        self.assertEqual(self.sizes("/api/embed"), [2048, 4096])
        self.assertEqual([body["truncate"] for called, body in self.ollama.calls if called == "/api/embed"],
                         [False, False])


if __name__ == "__main__":
    unittest.main()
