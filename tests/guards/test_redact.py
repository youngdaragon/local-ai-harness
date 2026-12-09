import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from local_ai_harness.guards import redact
from local_ai_harness.providers.transports import TASK_MODELS
from tests.support.fake_ollama import FakeOllama


def guard_model_module():
    from local_ai_harness.guards import model
    return model

# Built at run time so the repository holds no string shaped like a live credential.
API_KEY = "sk-proj-" + "Q9vX2mLr8TnB4kZp" + "7WcY1aHd"
GITHUB_TOKEN = "ghp_" + "7hYt2LqW9eRzX4cVbN1mK8pJ3sDfG6aU0oIi"


class Rules(unittest.TestCase):
    def test_structured_secrets_are_masked_by_rules_alone(self):
        cases = {
            f"OPENAI_API_KEY={API_KEY}\nPORT=8080": ("PORT=8080", API_KEY),
            f"push failed with {GITHUB_TOKEN}, commit 7af2135": ("7af2135", GITHUB_TOKEN),
            "카드 4532 7612 9038 4417 로 결제": ("결제", "4532 7612 9038 4417"),
            "주민등록번호 900314-2458113 회원": ("회원", "900314-2458113"),
            "연락처 010-4821-7730이고 주문 ORD-42": ("ORD-42", "010-4821-7730"),
            "메일 jiwoo.han@example.com 으로 회신": ("회신", "jiwoo.han@example.com"),
            "postgres://report:Wint3r-Plum-88@db.example.com:5432/sales": ("5432/sales", "Wint3r-Plum-88"),
            "Authorization: Bearer abcdefghijklmnop1234567890": ("Authorization", "abcdefghijklmnop1234567890"),
            "접속 ip=10.20.4.17. action=login": ("action=login", "10.20.4.17"),
            "Callback +1-202-555-0148.": ("Callback", "+1-202-555-0148"),
            "비밀번호: 오렌지나무42!": ("비밀번호", "오렌지나무42!"),
        }
        for text, (kept, secret) in cases.items():
            with self.subTest(text=text):
                masked, hits = redact.rule_mask(text)
                self.assertNotIn(secret, masked)
                self.assertIn(kept, masked)
                self.assertTrue(hits)

    def test_values_that_look_like_secrets_but_are_not_stay(self):
        for text in ("카드 4532 7612 9038 4415 는 Luhn 이 맞지 않는 번호", "API_KEY=<YOUR_API_KEY>",
                     "로컬 Ollama 127.0.0.1:11434", "문서 예시 IP 203.0.113.80.", "버전 4.12.0-rc.3, 해시 9b74c9897bac770ffc029102a200c5de"):
            with self.subTest(text=text):
                self.assertEqual(redact.rule_mask(text), (text, []))


class FakeGuardModel(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = patch.dict(os.environ, {"HARNESS_GPU_QUEUE": directory.name,
                                      "HARNESS_GATEWAY_TRACES": str(Path(directory.name) / "traces")})
        env.start()
        self.addCleanup(env.stop)
        self.spans = []
        self.ollama = FakeOllama(self, tags=[redact.MODEL], reply=self.answer)
        # Calls that leave out the port must reach the fake, never the real local Ollama.
        port = patch.object(guard_model_module(), "PORT", self.ollama.port)
        port.start()
        self.addCleanup(port.stop)

    def answer(self, path, body):
        if callable(self.spans):
            return self.spans(body)
        content = json.dumps({"spans": self.spans}, ensure_ascii=False)
        return {"model": body["model"], "done": True, "done_reason": "stop", "prompt_eval_count": 50,
                "eval_count": 10, "message": {"content": content}}



class ModelPass(FakeGuardModel):
    def test_text_left_without_prose_needs_no_model_call(self):
        result = redact.redact(f"{API_KEY} -> HTTP 200 OK", port=self.ollama.port)
        self.assertEqual(result["model_calls"], 0)
        self.assertTrue(result["send_allowed"])
        self.assertNotIn(API_KEY, result["text"])
        self.assertEqual(self.ollama.calls, [])

    def test_the_model_masks_what_rules_missed_and_only_exact_spans_count(self):
        self.spans = ["김서윤", "[EMAIL]", "님"]
        result = redact.redact("고객 김서윤 님(jiwoo@example.com)이 주문 ORD-0042 환불 요청", port=self.ollama.port)
        self.assertTrue(result["send_allowed"])
        self.assertEqual(result["model_calls"], 1)
        self.assertNotIn("김서윤", result["text"])
        self.assertNotIn("jiwoo@example.com", result["text"])
        self.assertIn("ORD-0042", result["text"])
        self.assertIn("[EMAIL]", result["text"])
        [(path, body)] = self.ollama.calls
        self.assertEqual(body["model"], redact.MODEL)
        self.assertIs(body["think"], False)
        self.assertNotIn("jiwoo@example.com", json.dumps(body, ensure_ascii=False))

    def test_a_span_the_text_does_not_hold_keeps_the_text_from_leaving(self):
        # The model saw a name but copied it wrong; masking the rest would still send the name.
        self.spans = ["김 서윤"]
        result = redact.redact("고객 김서윤 님 환불 요청", port=self.ollama.port)
        self.assertEqual((result["send_allowed"], result["failure"]), (False, "unmatched_span"))

    def test_a_span_differing_only_in_whitespace_is_masked(self):
        self.spans = ["서울시 강남구 테헤란로 12"]
        result = redact.redact("주소: 서울시  강남구\n테헤란로 12 로 보내주세요", port=self.ollama.port)
        self.assertTrue(result["send_allowed"])
        for part in ("강남구", "테헤란로"):
            self.assertNotIn(part, result["text"])
        self.assertIn("보내주세요", result["text"])

    def test_overlapping_spans_are_both_masked(self):
        self.spans = ["박도현 서울시", "서울시 강남구 테헤란로"]
        result = redact.redact("수령인 박도현 서울시 강남구 테헤란로 배송", port=self.ollama.port)
        self.assertTrue(result["send_allowed"])
        for part in ("박도현", "서울시", "강남구", "테헤란로"):
            self.assertNotIn(part, result["text"])
        self.assertIn("배송", result["text"])

    def test_a_span_across_two_fields_keeps_the_packet_from_leaving(self):
        self.spans = ["박도현\n강남구"]
        result = redact.redact_packet({"a": "메모 박도현", "b": "강남구 주소"}, port=self.ollama.port)
        self.assertEqual((result["send_allowed"], result["failure"]), (False, "unmatched_span"))

    def test_overlapping_repeats_of_one_span_are_all_masked(self):
        self.spans = ["도현도"]
        result = redact.redact("도현도현도 메모", port=self.ollama.port)
        self.assertTrue(result["send_allowed"])
        self.assertNotIn("현", result["text"])

    def test_a_span_across_two_fields_fails_even_when_a_third_field_holds_it(self):
        self.spans = ["박도현\n강남구"]
        packet = {"a": "메모 박도현", "b": "강남구 주소", "c": "박도현 강남구"}
        result = redact.redact_packet(packet, port=self.ollama.port)
        self.assertEqual((result["send_allowed"], result["failure"]), (False, "unmatched_span"))

    def test_a_marker_shaped_span_the_text_does_not_hold_fails(self):
        self.spans = ["[NAME]"]
        result = redact.redact("고객 김서윤 님 환불 요청", port=self.ollama.port)
        self.assertEqual((result["send_allowed"], result["failure"]), (False, "unmatched_span"))

    def test_model_spans_touch_neither_keys_nor_harness_fields(self):
        self.spans = ["task"]
        packet = {"task": "review the task", "note": "task 메모"}
        result = redact.redact_packet(packet, skip=("task",), port=self.ollama.port)
        self.assertTrue(result["send_allowed"])
        self.assertEqual(result["packet"], {"task": "review the task", "note": "[PII] 메모"})

    def test_keys_that_mask_to_one_name_keep_the_packet_from_leaving(self):
        result = redact.redact_packet({"a@example.com": "1", "b@example.com": "2"}, port=self.ollama.port)
        self.assertEqual((result["send_allowed"], result["failure"], result["model_calls"]),
                         (False, "key_collision", 0))

    def test_unencodable_text_in_a_harness_field_is_not_sent(self):
        result = redact.redact_packet({"criteria": "check \ud800"}, skip=("criteria",), port=self.ollama.port)
        self.assertEqual((result["send_allowed"], result["failure"]), (False, "invalid_text"))

    def test_a_late_answer_keeps_the_text_from_leaving(self):
        def slow(body):
            time.sleep(1.5)
            return {"model": body["model"], "done": True, "done_reason": "stop", "prompt_eval_count": 5,
                    "eval_count": 5, "message": {"content": json.dumps({"spans": []})}}
        self.spans = slow
        result = redact.redact("고객 메모 환불 요청", port=self.ollama.port, seconds=1)
        self.assertEqual((result["send_allowed"], result["failure"]), (False, "timeout"))

    def test_text_that_cannot_be_encoded_is_not_sent(self):
        result = redact.redact("고객 \ud800 메모", port=self.ollama.port)
        self.assertEqual((result["send_allowed"], result["failure"], result["model_calls"]),
                         (False, "invalid_text", 0))
        self.assertEqual(self.ollama.calls, [])

    def test_a_gpu_queue_failure_keeps_the_text_from_leaving(self):
        with patch.dict(os.environ, {"HARNESS_GPU_QUEUE": "relative/queue"}):
            result = redact.redact("고객 김서윤 님 환불 요청", port=self.ollama.port)
        self.assertEqual((result["send_allowed"], result["failure"], result["model_calls"]),
                         (False, "invalid_gpu_queue", 0))

    def test_failed_calls_and_time_are_recorded(self):
        self.spans = lambda body: 500
        result = redact.redact("고객 김서윤 님 환불 요청", port=self.ollama.port)
        self.assertEqual((result["send_allowed"], result["model_calls"]), (False, 1))
        self.assertIsInstance(result["elapsed_ms"], int)
        self.assertGreater(result["elapsed_ms"], 0)

    def test_any_model_failure_keeps_the_text_from_leaving(self):
        failures = {
            "server error": lambda body: 500,
            "not json": lambda body: {"model": body["model"], "done": True, "done_reason": "stop",
                                      "prompt_eval_count": 5, "eval_count": 5, "message": {"content": "no"}},
            "wrong shape": lambda body: {"model": body["model"], "done": True, "done_reason": "stop",
                                         "prompt_eval_count": 5, "eval_count": 5,
                                         "message": {"content": json.dumps({"spans": "김서윤"})}},
        }
        for name, reply in failures.items():
            with self.subTest(name):
                self.spans = reply
                result = redact.redact("고객 김서윤 님 환불 요청", port=self.ollama.port)
                self.assertFalse(result["send_allowed"])
                self.assertIsNotNone(result["failure"])

    def test_a_model_that_is_not_installed_keeps_the_text_from_leaving(self):
        self.ollama.tags = []
        result = redact.redact("고객 김서윤 님 환불 요청", port=self.ollama.port)
        self.assertEqual((result["send_allowed"], result["failure"]), (False, "model_unapproved"))

    def test_long_text_is_sent_in_bounded_chunks(self):
        line = "고객 메모: 배송 전에 연락 부탁드립니다.\n"
        text = line * (2 * redact.CHUNK_CHARS // len(line) + 1)
        result = redact.redact(text, port=self.ollama.port)
        self.assertTrue(result["send_allowed"])
        self.assertEqual(result["model_calls"], len(self.ollama.calls))
        self.assertGreaterEqual(result["model_calls"], 3)
        for _, body in self.ollama.calls:
            self.assertLessEqual(len(body["messages"][-1]["content"]), redact.CHUNK_CHARS)

    def test_packets_keep_harness_fields_and_enum_values_without_a_model(self):
        packet = {"task": "log_outcome", "criteria": "Decide from evidence.",
                  "records": [[3, "OK"], [7, "FAILED"]], "evidence": {"status": "UPSTREAM_TIMEOUT"}}
        result = redact.redact_packet(packet, skip=("task", "criteria"), port=self.ollama.port)
        self.assertEqual((result["packet"], result["model_calls"]), (packet, 0))

    def test_keys_numbers_and_harness_fields_still_pass_the_rules(self):
        packet = {"criteria": f"Check with {API_KEY}", "notes": {"jiwoo@example.com": "OK"},
                  "amount": 4532761290384417, "count": 3}
        result = redact.redact_packet(packet, skip=("criteria",), port=self.ollama.port)
        sent = json.dumps(result["packet"], ensure_ascii=False)
        for secret in (API_KEY, "jiwoo@example.com", "4532761290384417"):
            self.assertNotIn(secret, sent)
        self.assertEqual((result["packet"]["count"], result["model_calls"]), (3, 0))
        self.assertTrue(result["packet"]["criteria"].startswith("Check with "))

    def test_packet_values_are_masked_and_the_structure_is_kept(self):
        self.spans = ["박도현"]
        packet = {"task": "review", "artifact": {"note": "수령인 박도현, 연락처 010-4821-7730"}, "lines": [1, 2]}
        result = redact.redact_packet(packet, skip=("task",), port=self.ollama.port)
        self.assertTrue(result["send_allowed"])
        self.assertEqual(result["packet"]["task"], "review")
        self.assertEqual(result["packet"]["lines"], [1, 2])
        self.assertNotIn("박도현", result["packet"]["artifact"]["note"])
        self.assertNotIn("010-4821-7730", result["packet"]["artifact"]["note"])


class ConsoleReview(FakeGuardModel):
    """The console (external) reviewer receives only the redacted packet."""

    def review(self, packet):
        from contextlib import chdir
        from local_ai_harness.providers import review_opencode
        reply = json.dumps({"type": "text", "part": {"text": '{"outcome":"approved"}'}}).encode()
        with TemporaryDirectory() as directory, chdir(directory), \
                patch.object(review_opencode, "LOCAL_PORT", self.ollama.port), \
                patch.object(review_opencode, "run_bounded", return_value=("0", reply)) as backend:
            outcome = review_opencode.review("unused", packet, True)
        return outcome, backend

    def test_the_external_prompt_holds_only_masked_values(self):
        self.spans = ["박도현"]
        packet = {"task": "Determine one log request outcome", "criteria": "Use matching records.",
                  "artifact": {"note": "수령인 박도현 jiwoo@example.com 문의"}, "decision": "OK"}
        outcome, backend = self.review(packet)
        self.assertEqual(outcome["outcome"], "approved")
        prompt = backend.call_args.args[0][-1]
        self.assertNotIn("박도현", json.loads(prompt.split("Packet: ", 1)[1], strict=False)["artifact"]["note"])
        self.assertNotIn("jiwoo@example.com", prompt)
        self.assertIn("Use matching records.", prompt)

    def test_nothing_is_sent_when_redaction_cannot_finish(self):
        self.spans = lambda body: 500
        outcome, backend = self.review({"task": "review", "artifact": {"note": "수령인 박도현"}})
        self.assertEqual((outcome["outcome"], outcome["reason"]), ("denied", "redaction_unavailable"))
        backend.assert_not_called()
        self.assertEqual((outcome["redaction"]["model_calls"], outcome["redaction"]["failure"]),
                         (1, "http_500"))

    def test_the_review_reply_records_the_redaction_cost(self):
        self.spans = ["박도현"]
        outcome, _ = self.review({"task": "review", "artifact": {"note": "수령인 박도현"}})
        self.assertEqual(outcome["redaction"]["model_calls"], 1)
        self.assertIsNone(outcome["redaction"]["failure"])
        self.assertIsInstance(outcome["redaction"]["elapsed_ms"], int)


if __name__ == "__main__":
    unittest.main()
