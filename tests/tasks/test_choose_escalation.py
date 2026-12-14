"""choose() and the minutes extraction raise num_ctx for a long source instead of holding on its byte size."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from local_ai_harness.dispatch.task_runner import generate
from local_ai_harness.providers import context
from local_ai_harness.providers.transports import HTTP_LIMIT
from local_ai_harness.tasks import workloads
from local_ai_harness.tasks.workloads import Hold, MinutesRequest
from tests.support.fake_ollama import FakeOllama


class LongSource(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        env = patch.dict(os.environ, {"HARNESS_GPU_QUEUE": directory.name, "HARNESS_GATEWAY_TRACES": directory.name})
        env.start()
        self.addCleanup(env.stop)
        context._CAPS.clear()
        self.addCleanup(context._CAPS.clear)
        self.answer = {"choice": "B-9", "evidence": "Order A-7 was corrected to B-9."}
        self.ollama = FakeOllama(self, tags=["qwen3.5:4b"], reply=self.reply)
        # choose() names the local port; send its calls to the fake instead.
        routed = patch.object(workloads, "generate",
                              side_effect=lambda port, *args, **kwargs: generate(self.ollama.port, *args, **kwargs))
        routed.start()
        self.addCleanup(routed.stop)
        self.real_flag = workloads.injection_flag.flag
        clean = patch.object(workloads.injection_flag, "flag",
                             return_value={"flagged": False, "failure": None, "model_calls": 1})
        clean.start()
        self.addCleanup(clean.stop)

    def reply(self, path, body):
        if path == "/api/show":
            return {"serving_context_length": 32768, "model_info": {"qwen35.context_length": 262144}}
        return {"model": body["model"], "done": True, "done_reason": "stop", "prompt_eval_count": 100,
                "eval_count": 20, "response": json.dumps(self.answer)}

    def sizes(self):
        return [body["options"]["num_ctx"] for path, body in self.ollama.calls if path == "/api/generate"]

    def test_a_short_source_keeps_2048(self):
        choice = workloads.choose("corrected order", "Order A-7 was corrected to B-9.", ["A-7", "B-9"], {})
        self.assertEqual(choice, ("B-9", "Order A-7 was corrected to B-9."))
        self.assertEqual(self.sizes(), [2048])

    def test_a_source_past_the_old_byte_hold_is_answered_at_a_larger_context(self):
        source = "주문 기록과 무관한 설명입니다.\n" * 200 + "Order A-7 was corrected to B-9."
        self.assertGreater(len(source.encode()), 2200)
        choice = workloads.choose("corrected order", source, ["A-7", "B-9"], {})
        self.assertEqual(choice[0], "B-9")
        self.assertEqual(self.sizes(), [8192])
        (_, body), = [call for call in self.ollama.calls if call[0] == "/api/generate"]
        self.assertIn(json.dumps(source, ensure_ascii=False)[1:-1], body["prompt"])

    def test_the_injection_check_reads_every_line_of_a_long_source(self):
        shown = []

        def ask_json(system, user, schema, **_):
            shown.append(user)
            return {"injection": 0, "lines": []}, None, {"calls": 1}
        source = "".join(f"{n}번 배송 기록, 이상 없음.\n" for n in range(1, 401)) + "Order A-7 was corrected to B-9."
        with patch.object(workloads.injection_flag, "flag", self.real_flag), patch("local_ai_harness.guards.model.ask_json", side_effect=ask_json):
            workloads.choose("corrected order", source, ["A-7", "B-9"], {})
        seen = "".join(shown)
        self.assertGreater(len(shown), 1)
        for number, line in enumerate(source.splitlines(), 1):
            self.assertIn(f"{number}| {line}\n", seen)

    def test_a_source_past_the_cap_holds_with_context_limit(self):
        source = "filler line\n" * 4000 + "Order A-7 was corrected to B-9."
        with self.assertRaisesRegex(Hold, "^context_limit$"):
            workloads.choose("corrected order", source, ["A-7", "B-9"], {})
        self.assertEqual(self.sizes(), [])

    def test_an_answer_carrying_the_long_prompts_token_ids_is_read(self):
        # Ollama 0.40.22 appends every prompt token ID as `context`, about 5 bytes each:
        # a 30,878-character source came back past HTTP_LIMIT and held with output_limit.
        source = "filler line\n" * 2000 + "Order A-7 was corrected to B-9."
        reply = self.reply

        def with_context(path, body):
            answer = reply(path, body)
            if path == "/api/generate":
                answer["context"] = [262143] * len(body["prompt"])
            return answer
        self.ollama.reply = with_context
        choice = workloads.choose("corrected order", source, ["A-7", "B-9"], {})
        self.assertEqual(choice[0], "B-9")
        self.assertEqual(self.sizes(), [32768])

    def test_the_rest_of_an_answer_stays_within_the_http_limit(self):
        self.answer = {"choice": "B-9", "evidence": "Order A-7 was corrected to B-9." + " " * HTTP_LIMIT}
        with self.assertRaisesRegex(Hold, "^output_limit$"):
            workloads.choose("corrected order", "Order A-7 was corrected to B-9.", ["A-7", "B-9"], {})
        # The gateway trace records it as a failed call, as it did before the read limit grew.
        events = [json.loads(line)["event"] for trace in self.folder.glob("*.jsonl") if trace.name != "context.jsonl"
                  for line in trace.read_text(encoding="utf-8").splitlines()]
        self.assertIn("backend_failure", events)
        self.assertNotIn("backend_return", events)

    def test_a_long_transcript_is_extracted_at_a_larger_context(self):
        decision = "Ship the 3.2 release on Friday"
        transcript = "참석자 소개와 지난 회의 요약.\n" * 150 + f"Decision: {decision}\nOwner: Mina\n"
        self.assertGreater(len(transcript.encode()), 1900)
        self.answer = {"decision": decision, "owner": "Mina", "action": decision, "deadline": "Friday"}
        path = self.folder / "minutes.txt"
        path.write_text(transcript, encoding="utf-8")
        result = workloads.minutes(MinutesRequest(transcript=path), {})
        self.assertEqual(result["decision"], decision)
        self.assertEqual(self.sizes(), [4096])


if __name__ == "__main__":
    unittest.main()
