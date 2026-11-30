import base64
import json
from gateway_fixture_env import setUpModule
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import harness
from transports import TASK_MODELS


class DispatchTasks(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def cli(self, *args):
        output = StringIO()
        argv = ["harness.py", "dispatch", "--job", str(self.directory / "job.json"), *args]
        with patch.object(sys, "argv", argv), redirect_stdout(output), \
                patch("dispatch.invoke", return_value=("1", {}, 0)):
            code = harness.main()
        return code, json.loads(output.getvalue())

    def ollama(self, model_names, replies, *, remote=()):
        calls = []
        replies = iter(replies)
        models = [{"name": model, "digest": TASK_MODELS[model],
                   **({"remote_host": "example.invalid"} if model in remote else {})}
                  for model in model_names]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def respond(self, value):
                body = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.respond({"models": models})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, body))
                answer = next(replies, None)
                if answer is None:
                    self.send_error(500)
                    return
                if callable(answer):
                    answer = answer(body)
                content, reason = answer if isinstance(answer, tuple) else (answer, "stop")
                self.respond({"model": body["model"], "done": True, "done_reason": reason,
                              "prompt_eval_count": 100, "eval_count": 30,
                              "response": content, "message": {"content": content}})

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port_patch = patch("dispatch.OLLAMA_PORT", server.server_port)
        port_patch.start()
        self.addCleanup(port_patch.stop)
        return calls

    def test_translation_is_reviewed_locally_and_resume_reuses_result(self):
        source = self.directory / "maintenance.txt"
        source.write_text("기존 백업은 삭제하지 마세요.", encoding="utf-8")
        args = ("--task", "translate", "--input", str(source), "--source-language",
                "Korean", "--target-language", "English")
        calls = self.ollama(
            ("gemma4:latest", "gemma4:26b-a4b-it-qat"),
            ["Do not delete the existing backups.",
             '{"outcome":"approved","reason":"Preserves the prohibition."}'],
        )
        with patch("dispatch.ask_jev") as jev:
            code, job = self.cli(*args)
            self.assertEqual(self.cli("--resume"), (code, job))
            jev.assert_not_called()
        self.assertEqual(code, 0)
        self.assertEqual(job["status"], "approved")
        self.assertEqual(job["worker"]["artifact"]["result"], "Do not delete the existing backups.")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "/api/generate")
        self.assertNotEqual(calls[0][1]["model"], calls[1][1]["model"])
        self.assertIn("기존 백업은 삭제하지 마세요.", calls[1][1]["messages"][0]["content"])

    def test_vision_sends_original_image_and_question_to_both_models(self):
        encoded = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/"
                   "x8AAwMCAO+j7iUAAAAASUVORK5CYII=")
        source = self.directory / "input.png"
        source.write_bytes(base64.b64decode(encoded))
        calls = self.ollama(
            ("bonsai-2:27b", "gemma4:12b"),
            ["The image contains one pixel.", '{"outcome":"approved","reason":"Matches the image."}'],
        )
        code, job = self.cli("--task", "vision", "--input", str(source),
                             "--prompt", "How many pixels are visible?")
        self.assertEqual(code, 0)
        self.assertEqual(job["worker"]["artifact"]["result"], "The image contains one pixel.")
        self.assertEqual(len(calls), 2)
        for endpoint, body in calls:
            self.assertEqual(endpoint, "/api/chat")
            message = body["messages"][0]
            self.assertEqual(message["images"], [encoded])
            self.assertIn("How many pixels are visible?", message["content"])

    def test_python_reassigns_invalid_source_and_returns_unexecuted_code(self):
        source = self.directory / "spec.txt"
        source.write_text("Define answer() returning 42.", encoding="utf-8")
        artifact = "def answer():\n    return 42\n\nraise RuntimeError('never execute during dispatch')"
        approved = '{"outcome":"approved","reason":"Reviewed."}'
        calls = self.ollama(
            ("ornith-1.5:9b", "gemma4:26b-a4b-it-qat"),
            ["  answer = 42", f"```python\n{artifact}\n```",
             lambda body: approved if body["options"]["num_predict"] >= 512 else (approved, "length")],
        )
        code, job = self.cli("--task", "codegen", "--input", str(source))
        self.assertEqual(code, 0)
        self.assertEqual(job["worker_history"][0]["failure"], "invalid_python")
        self.assertEqual(job["worker"]["artifact"]["result"], artifact + "\n")
        self.assertEqual(len(calls), 3)
        self.assertIn("invalid_python", calls[1][1]["messages"][0]["content"])
        self.assertEqual([review["model"] for review in job["reviews"]], ["ornith-1.5:9b"])

    def test_invalid_review_can_be_retried_with_original_input(self):
        source = self.directory / "input.txt"
        source.write_text("Behold.", encoding="utf-8")
        calls = self.ollama(("gemma4:latest", "gemma4:26b-a4b-it-qat"),
                            ["보라.", '{"outcome":"approved"}',
                             '{"outcome":"approved","reason":"Meaning preserved."}'])
        code, held = self.cli("--task", "translate", "--input", str(source), "--source-language",
                              "English", "--target-language", "Korean")
        self.assertEqual((code, held["reason"]), (2, "no_local_review"))
        self.assertEqual(held["reviews"][0]["reason"], "invalid_output")
        source.unlink()
        self.assertEqual(self.cli("--resume"), (code, held))
        code, approved = self.cli("--resume", "--retry-unavailable")
        self.assertEqual(code, 0)
        self.assertEqual(approved["worker"], held["worker"])
        self.assertEqual(len(calls), 3)
        self.assertIn("Behold.", calls[-1][1]["messages"][0]["content"])

    def test_successful_retry_can_send_revised_result_to_other_reviewer(self):
        source = self.directory / "input.txt"
        source.write_text("Stay here.", encoding="utf-8")
        calls = self.ollama(("gemma4:latest", "gemma4:26b-a4b-it-qat"),
                            ["Venez ici.", '{"outcome":"revise"}',
                             '{"outcome":"revise","reason":"Preserve the imperative to stay."}', "Restez ici.",
                             '{"outcome":"approved","reason":"The action and tone are correct."}'])
        code, held = self.cli("--task", "translate", "--input", str(source), "--source-language",
                              "English", "--target-language", "French")
        self.assertEqual((code, held["reason"]), (2, "no_local_review"))
        code, revised = self.cli("--resume", "--retry-unavailable")
        self.assertEqual(code, 0)
        self.assertEqual(revised["worker"]["artifact"]["result"], "Restez ici.")
        self.assertEqual([x["model"] for x in revised["reviews"]],
                         ["gemma4:26b-a4b-it-qat", "gemma4:26b-a4b-it-qat", "gemma4:latest"])
        self.assertEqual(len(calls), 5)

    def test_unsupported_python_cannot_start_a_codegen_job(self):
        source = self.directory / "spec.txt"
        source.write_text("Define answer() returning 42.", encoding="utf-8")
        calls = self.ollama(("ornith-1.5:9b",), ["def answer():\n    return 42"])
        with patch("codegen.version_info", (3, 12, 0)):
            self.assertEqual(self.cli("--task", "codegen", "--input", str(source)),
                             (1, {"error": "python_3_11_required"}))
        self.assertFalse((self.directory / "job.json").exists())
        self.assertEqual(calls, [])

    def test_length_limited_review_cannot_approve_a_job(self):
        source = self.directory / "input.txt"
        source.write_text("Hello.", encoding="utf-8")
        self.ollama(("gemma4:latest", "gemma4:26b-a4b-it-qat"),
                    ["Bonjour.", ('{"outcome":"approved","reason":"Looks good."}', "length")])
        code, held = self.cli("--task", "translate", "--input", str(source), "--source-language",
                              "English", "--target-language", "French")
        self.assertEqual((code, held["reason"]), (2, "no_local_review"))
        self.assertEqual(held["reviews"][0]["reason"], "generation_limit")

    def test_matching_digest_on_remote_tag_is_never_called(self):
        source = self.directory / "input.txt"
        source.write_text("Local only.", encoding="utf-8")
        calls = self.ollama(("gemma4:latest",), [], remote=("gemma4:latest",))
        with patch("dispatch.ask_jev") as jev:
            code, held = self.cli("--task", "translate", "--input", str(source), "--source-language",
                                  "English", "--target-language", "French")
            jev.assert_not_called()
        self.assertEqual(code, 2)
        self.assertEqual(held["reason"], "revision_limit")
        self.assertEqual([worker["failure"] for worker in held["worker_history"]],
                         ["model_unapproved", "model_unapproved"])
        self.assertEqual(calls, [])
        self.assertEqual(held["reviews"], [])

    def test_rejects_log_and_external_review_options_on_new_jobs(self):
        source = self.directory / "input.txt"
        source.write_text("Local only.", encoding="utf-8")
        for conflict in (("--format", "kv"), ("--use-jev",), ("--reviewers", "missing.json")):
            with self.subTest(conflict=conflict):
                self.assertEqual(
                    self.cli("--task", "translate", "--input", str(source), "--source-language", "English",
                             "--target-language", "French", *conflict),
                    (1, {"error": "conflicting_task_options"}),
                )
                self.assertFalse((self.directory / "job.json").exists())

    def test_document_sends_source_and_edit_instruction_for_local_review(self):
        source = self.directory / "minutes.md"
        source.write_text("We closed 12 support requests and transferred 2 to billing.", encoding="utf-8")
        calls = self.ollama(("gemma4:latest", "gemma4:26b-a4b-it-qat"),
                            ["We closed 120 support requests.",
                             "We closed 12 support requests and sent 2 to billing.",
                             '{"outcome":"approved","reason":"Both counts and actions were preserved."}'])
        code, job = self.cli("--task", "document", "--input", str(source),
                             "--prompt", "Tighten the sentence while preserving both counts.")
        self.assertEqual(code, 0)
        self.assertEqual(job["worker"]["artifact"]["result"],
                         "We closed 12 support requests and sent 2 to billing.")
        self.assertTrue(job["worker_history"][0]["artifact"]["needs_review"])
        self.assertEqual(len(calls), 3)
        review_prompt = calls[-1][1]["messages"][-1]["content"]
        self.assertIn("transferred 2", review_prompt)
        self.assertIn("preserving both counts", review_prompt)
