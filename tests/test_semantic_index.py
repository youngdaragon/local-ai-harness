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

    def test_small_files_share_one_embedding_call(self):
        for number in range(5):
            (self.root / f"note{number}.md").write_bytes(b"refund note" + bytes([10]))
        result = semantic_index.build(self.root, records=self.records)
        self.assertEqual((len(result.payload["indexed"]), result.payload["model_calls"]), (7, 1))

    def test_a_failed_shared_call_names_every_file_in_it(self):
        self.ollama.reply = lambda path, body: 400
        result = semantic_index.build(self.root, records=self.records)
        self.assertEqual((result.payload["failure"], result.payload["files"]), ("http_400", ["docs/billing.md", "ops.md"]))

    def test_only_changed_files_are_embedded_again_and_deleted_ones_leave(self):
        semantic_index.build(self.root, records=self.records)
        before = len(self.inputs())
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

    def test_the_query_asks_for_source_code_as_well_as_documents(self):
        # Korean questions drifted to Korean documents; naming code in the instruction pulled code answers up.
        semantic_index.build(self.root, records=self.records)
        semantic_index.search(self.root, "환불 처리 코드는 어디 있나?", records=self.records)
        self.assertEqual(self.ollama.calls[-1][1]["input"][0],
                         "Instruct: Given a question in Korean, retrieve the source code or document passage of the "
                         "repository that implements or answers it\nQuery: 환불 처리 코드는 어디 있나?")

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

    def test_secret_names_and_record_folders_are_skipped_in_any_letter_case(self):
        for name in (".ENV", "prod.env", "app.env.local", "id_dsa", "server.PEM"):
            (self.root / name).write_bytes(b"refund secret\n")
        (self.root / "app.env.example").write_bytes(b"REFUND_URL=\n")
        for folder in (".Git", ".RUNS"):
            (self.root / folder).mkdir(exist_ok=True)
            (self.root / folder / "notes.md").write_bytes(b"refund invoice\n")
        result = semantic_index.build(self.root, records=self.records)
        self.assertEqual(sorted(result.payload["indexed"]), ["app.env.example", "docs/billing.md", "ops.md"])

    def test_a_root_that_is_a_record_or_git_folder_is_refused(self):
        for folder in (".runs", ".GIT"):
            (self.root / folder).mkdir(exist_ok=True)
            result = semantic_index.build(self.root / folder, records=self.records)
            self.assertEqual((result.exit_code, result.payload["error"]), (1, "invalid_root"))
        self.assertEqual(self.ollama.calls, [])

    def test_the_records_folder_inside_the_root_is_not_indexed(self):
        records = self.root / "out"
        semantic_index.build(self.root, records=records)
        again = semantic_index.build(self.root, records=records)
        self.assertEqual(again.payload["indexed"], [])
        self.assertFalse(any(name.startswith("out/") for name in again.payload["skipped"]))

    @unittest.skipUnless(os.name == "nt", "directory junctions are a Windows feature")
    def test_a_junction_leading_outside_the_root_is_not_followed(self):
        import _winapi
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "leak.md").write_bytes(b"refund invoice outside\n")
        _winapi.CreateJunction(str(outside), str(self.root / "linked"))
        result = semantic_index.build(self.root, records=self.records)
        self.assertNotIn("linked/leak.md", result.payload["indexed"])
        self.assertNotIn("refund invoice outside\n", self.inputs())

    def test_oversized_and_non_utf8_files_are_reported_as_skipped(self):
        (self.root / "big.md").write_bytes(b"a" * (semantic_index.FILE_LIMIT + 1))
        result = semantic_index.build(self.root, records=self.records)
        self.assertEqual(result.payload["skipped"], {"big.md": "too_large", "image.png": "not_utf8"})

    def test_a_file_that_cannot_be_read_keeps_its_previous_entry(self):
        semantic_index.build(self.root, records=self.records)
        (self.root / "ops.md").write_bytes(b"Changed text about the schedule.\n")
        read = Path.read_bytes

        def failing(path):
            if path.name == "ops.md":
                raise PermissionError("locked")
            return read(path)
        with patch.object(Path, "read_bytes", failing):
            result = semantic_index.build(self.root, records=self.records)
        self.assertEqual((result.exit_code, result.payload["removed"]), (0, []))
        self.assertEqual(result.payload["skipped"]["ops.md"], "unreadable")
        found = semantic_index.search(self.root, "backup before deploy", records=self.records)
        self.assertIn("Nightly backup", found.payload["results"][0]["text"])

    def test_a_folder_that_cannot_be_listed_stops_the_run_and_keeps_the_index(self):
        semantic_index.build(self.root, records=self.records)
        calls = len(self.ollama.calls)

        def failing(top, onerror=None, **options):
            onerror(PermissionError("denied"))
            yield str(top), [], ["ops.md"]
        with patch.object(semantic_index.os, "walk", failing), patch.object(Path, "read_bytes") as read:
            result = semantic_index.build(self.root, records=self.records)
        self.assertEqual((result.exit_code, result.payload["failure"]), (1, "walk_failed"))
        self.assertEqual((read.call_count, len(self.ollama.calls)), (0, calls))
        found = semantic_index.search(self.root, "refund invoice", records=self.records)
        self.assertEqual(found.payload["results"][0]["path"], "docs/billing.md")

    def test_a_file_whose_details_cannot_be_read_is_skipped_and_the_run_goes_on(self):
        checked = Path.is_symlink

        def failing(path):
            if path.name == "ops.md":
                raise PermissionError("denied")
            return checked(path)
        with patch.object(Path, "is_symlink", failing):
            result = semantic_index.build(self.root, records=self.records)
        self.assertEqual((result.exit_code, result.payload["skipped"]["ops.md"]), (0, "unreadable"))
        self.assertEqual(result.payload["indexed"], ["docs/billing.md"])

    @unittest.skipUnless(os.name == "nt", "directory junctions are a Windows feature")
    def test_a_junction_into_a_skipped_folder_inside_the_root_is_not_followed(self):
        import _winapi
        hidden = self.root / ".git" / "hooks"
        hidden.mkdir(parents=True)
        (hidden / "notes.md").write_bytes(b"refund invoice hidden" + bytes([10]))
        _winapi.CreateJunction(str(hidden), str(self.root / "hooks"))
        result = semantic_index.build(self.root, records=self.records)
        self.assertNotIn("hooks/notes.md", result.payload["indexed"])

    def test_a_root_below_a_record_or_git_folder_is_refused(self):
        inner = self.root / ".git" / "info"
        inner.mkdir(parents=True)
        result = semantic_index.build(inner, records=self.records)
        self.assertEqual((result.exit_code, result.payload["error"]), (1, "invalid_root"))

    def test_vectors_that_are_not_finite_or_differ_in_size_are_refused(self):
        self.ollama.reply = lambda path, body: {"model": body["model"],
                                                "embeddings": [[1.0, 0.0]] + [[1.0]] * (len(body["input"]) - 1)}
        (self.root / "docs" / "billing.md").unlink()
        (self.root / "two.md").write_bytes(("a" * 1000 + "\n" + "b" * 1000 + "\n").encode())
        self.assertEqual(semantic_index.build(self.root, records=self.records).payload["failure"], "invalid_output")
        self.ollama.reply = lambda path, body: {"model": body["model"], "embeddings": [[float("nan")]] * len(body["input"])}
        self.assertEqual(semantic_index.build(self.root, records=self.records).payload["failure"], "invalid_output")

    def test_vectors_of_a_new_size_do_not_mix_with_the_existing_index(self):
        semantic_index.build(self.root, records=self.records)
        (self.root / "ops.md").write_bytes(b"Changed text about the schedule.\n")
        self.ollama.reply = lambda path, body: {"model": body["model"], "embeddings": [[1.0, 0.0]] * len(body["input"])}
        result = semantic_index.build(self.root, records=self.records)
        self.assertEqual((result.exit_code, result.payload["failure"]), (1, "dimension_mismatch"))

    def test_values_outside_the_float32_range_are_refused(self):
        for value in (1e100, 10 ** 400):
            self.ollama.reply = lambda path, body, value=value: {"model": body["model"],
                                                                  "embeddings": [[value]] * len(body["input"])}
            result = semantic_index.build(self.root, records=self.records)
            self.assertEqual((result.exit_code, result.payload["failure"]), (1, "invalid_output"))

    def test_stored_vectors_of_another_size_fail_the_search(self):
        semantic_index.build(self.root, records=self.records)
        path = next((self.records / "index").glob("*.json"))
        index = json.loads(path.read_text(encoding="utf-8"))
        index["files"]["ops.md"]["chunks"][0]["vector"] = semantic_index._pack([1.0])
        path.write_text(json.dumps(index), encoding="utf-8")
        result = semantic_index.search(self.root, "refund", records=self.records)
        self.assertEqual((result.exit_code, result.payload["failure"]), (1, "invalid_index"))

    def test_an_index_without_a_vector_size_is_rebuilt(self):
        semantic_index.build(self.root, records=self.records)
        path = next((self.records / "index").glob("*.json"))
        index = json.loads(path.read_text(encoding="utf-8"))
        del index["dimension"]
        path.write_text(json.dumps(index), encoding="utf-8")
        result = semantic_index.build(self.root, records=self.records)
        self.assertEqual(sorted(result.payload["indexed"]), ["docs/billing.md", "ops.md"])

    def test_a_file_whose_real_path_cannot_be_found_is_not_read(self):
        real = os.path.realpath

        def failing(path, *, strict=False):
            if str(path).endswith("ops.md"):
                if strict:
                    raise PermissionError("denied")
                return str(path)
            return real(path, strict=strict)
        with patch.object(semantic_index.os.path, "realpath", failing):
            result = semantic_index.build(self.root, records=self.records)
        self.assertEqual((result.exit_code, result.payload["skipped"]["ops.md"]), (0, "unreadable"))
        self.assertNotIn("Nightly backup runs before the deploy queue drains.\n", self.inputs())

    @unittest.skipUnless(os.name == "nt", "directory junctions are a Windows feature")
    def test_a_root_reached_through_a_record_folder_is_refused(self):
        import _winapi
        (self.root / "visible").mkdir()
        _winapi.CreateJunction(str(self.root / "visible"), str(self.root / ".runs" / "link"))
        result = semantic_index.build(self.root / ".runs" / "link", records=self.records)
        self.assertEqual((result.exit_code, result.payload["error"]), (1, "invalid_root"))

    def test_an_empty_folder_can_be_indexed_and_searched(self):
        empty = self.base / "empty"
        empty.mkdir()
        self.assertEqual(semantic_index.build(empty, records=self.records).exit_code, 0)
        result = semantic_index.search(empty, "refund", records=self.records)
        self.assertEqual((result.exit_code, result.payload["results"]), (0, []))

    def test_values_up_to_the_float32_limit_are_kept(self):
        self.ollama.reply = lambda path, body: {"model": body["model"], "embeddings": [[3.401e38]] * len(body["input"])}
        self.assertEqual(semantic_index.build(self.root, records=self.records).exit_code, 0)

    def test_a_query_vector_of_another_size_fails_the_search(self):
        semantic_index.build(self.root, records=self.records)
        self.ollama.reply = lambda path, body: {"model": body["model"], "embeddings": [[1.0, 0.0]]}
        result = semantic_index.search(self.root, "refund", records=self.records)
        self.assertEqual((result.exit_code, result.payload["failure"]), (1, "dimension_mismatch"))

    def test_lines_end_only_at_newlines(self):
        pieces = list(semantic_index.chunks("one\x0btwo\rthree\nfour\n"))
        self.assertEqual(pieces, [(1, 2, "one\x0btwo\rthree\nfour\n")])

    def test_an_index_written_for_another_root_is_not_used(self):
        semantic_index.build(self.root, records=self.records)
        path = next((self.records / "index").glob("*.json"))
        index = json.loads(path.read_text(encoding="utf-8"))
        index["root"] = str(self.base / "elsewhere")
        path.write_text(json.dumps(index), encoding="utf-8")
        result = semantic_index.search(self.root, "refund", records=self.records)
        self.assertEqual((result.exit_code, result.payload["error"]), (1, "index_missing"))

    def test_commands_print_json(self):
        with patch("builtins.print") as printed:
            self.assertEqual(cli.main(["index", "--root", str(self.root), "--records", str(self.records)]), 0)
            code = cli.main(["semantic-search", "--root", str(self.root), "--query", "refund invoice",
                             "--records", str(self.records)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed.call_args.args[0])["results"][0]["path"], "docs/billing.md")


if __name__ == "__main__":
    unittest.main()
