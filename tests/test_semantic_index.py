import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from local_ai_harness import cli, semantic_index
from tests.support.fake_ollama import FakeOllama

WORDS = ("refund", "invoice", "backup", "deploy", "queue", "password", "translate", "schedule")


def vector(text):
    """A tiny bag-of-words embedding: texts sharing words point the same way."""
    lowered = text.lower()
    values = [float(lowered.count(word)) for word in WORDS] + [0.01]
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values]


class SemanticIndex(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.root = self.base / "repo"
        self.records = self.base / ".runs"
        (self.root / "docs").mkdir(parents=True)
        (self.root / "docs" / "billing.md").write_text("# Billing\nHow a refund is issued against an invoice.\n",
                                                       encoding="utf-8")
        (self.root / "ops.md").write_text("Nightly backup runs before the deploy queue drains.\n", encoding="utf-8")
        (self.root / ".env").write_text("PASSWORD=backup-refund-secret\n", encoding="utf-8")
        (self.root / ".runs").mkdir()
        (self.root / ".runs" / "input.txt").write_text("refund refund refund\n", encoding="utf-8")
        (self.root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff")
        env = patch.dict(os.environ, {"HARNESS_GPU_QUEUE": str(self.base / "queue"),
                                      "HARNESS_GATEWAY_TRACES": str(self.base / "traces")})
        env.start()
        self.addCleanup(env.stop)
        self.ollama = FakeOllama(self, tags=[semantic_index.MODEL], reply=self.answer)
        port = patch.object(semantic_index, "PORT", self.ollama.port)
        port.start()
        self.addCleanup(port.stop)

    def answer(self, path, body):
        self.assertEqual(path, "/api/embed")
        return {"model": body["model"], "embeddings": [vector(text) for text in body["input"]],
                "prompt_eval_count": 10}

    def inputs(self):
        return [text for _, body in self.ollama.calls for text in body["input"]]

    def test_indexing_embeds_text_files_on_the_cpu_and_skips_secrets_and_run_records(self):
        result = semantic_index.build(self.root, records=self.records)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(sorted(result.payload["indexed"]), ["docs/billing.md", "ops.md"])
        self.assertEqual(result.payload["model_calls"], len(self.ollama.calls))
        sent = "\n".join(self.inputs())
        self.assertNotIn("backup-refund-secret", sent)
        self.assertNotIn("refund refund refund", sent)
        for _, body in self.ollama.calls:
            self.assertEqual(body["options"]["num_gpu"], 0)
            self.assertEqual(body["model"], semantic_index.MODEL)
        self.assertTrue(any((self.records / "index").iterdir()))

    def test_only_changed_files_are_embedded_again_and_deleted_ones_leave(self):
        semantic_index.build(self.root, records=self.records)
        before = len(self.ollama.calls)
        (self.root / "ops.md").write_bytes(b"The deploy queue now waits for the schedule.\n")
        (self.root / "docs" / "billing.md").unlink()
        result = semantic_index.build(self.root, records=self.records)
        self.assertEqual((result.payload["indexed"], result.payload["removed"]), (["ops.md"], ["docs/billing.md"]))
        self.assertEqual(self.inputs()[before:], ["The deploy queue now waits for the schedule.\n"])
        unchanged = semantic_index.build(self.root, records=self.records)
        self.assertEqual((unchanged.payload["indexed"], unchanged.payload["model_calls"]), ([], 0))

    def test_search_returns_the_closest_chunks_with_their_place(self):
        semantic_index.build(self.root, records=self.records)
        result = semantic_index.search(self.root, "Where is the refund for an invoice explained?", records=self.records)
        self.assertEqual(result.exit_code, 0)
        top = result.payload["results"][0]
        self.assertEqual((top["path"], top["start_line"], top["end_line"]), ("docs/billing.md", 1, 2))
        self.assertLessEqual(len(result.payload["results"]), semantic_index.TOP_K)
        self.assertEqual(result.payload["model_calls"], 1)
        self.assertTrue(self.ollama.calls[-1][1]["input"][0].startswith("Instruct: "))

    def test_long_files_are_split_into_bounded_chunks_on_line_ends(self):
        line = "The backup schedule is checked by the deploy queue.\n"
        (self.root / "ops.md").write_text(line * (3 * semantic_index.CHUNK_CHARS // len(line)), encoding="utf-8")
        semantic_index.build(self.root, records=self.records)
        pieces = [text for text in self.inputs() if text.startswith("The backup")]
        self.assertGreaterEqual(len(pieces), 3)
        self.assertTrue(all(len(text) <= semantic_index.CHUNK_CHARS and text.endswith("\n") for text in pieces))

    def test_search_without_an_index_is_an_input_error(self):
        result = semantic_index.search(self.root, "refund", records=self.records)
        self.assertEqual((result.exit_code, result.payload["error"]), (1, "index_missing"))

    def test_a_failed_embedding_keeps_the_previous_index(self):
        semantic_index.build(self.root, records=self.records)
        (self.root / "ops.md").write_text("Changed text about the schedule.\n", encoding="utf-8")
        self.ollama.reply = lambda path, body: 500
        result = semantic_index.build(self.root, records=self.records)
        self.assertEqual((result.exit_code, result.payload["failure"]), (1, "http_500"))
        self.ollama.reply = self.answer
        found = semantic_index.search(self.root, "backup before deploy", records=self.records)
        self.assertIn("Nightly backup", found.payload["results"][0]["text"])

    def test_commands_print_json(self):
        with patch("builtins.print") as printed:
            self.assertEqual(cli.main(["index", "--root", str(self.root), "--records", str(self.records)]), 0)
            code = cli.main(["semantic-search", "--root", str(self.root), "--query", "refund invoice",
                             "--records", str(self.records)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed.call_args.args[0])["results"][0]["path"], "docs/billing.md")


if __name__ == "__main__":
    unittest.main()
