import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from local_ai_harness.dispatch import task_runner as dispatch_tasks
from examples.library import runner
from examples.library.library import Library


class FixedLibrary(unittest.TestCase):
    def test_restores_queue_and_event_history_independently(self):
        original = Library()
        self.assertEqual(original.apply("1", "reserve", "책", "A"), "reserved")
        self.assertEqual(original.apply("2", "return", "책", "B"), "not_borrower")
        exported = json.loads(json.dumps(original.snapshot()))
        restored = Library(exported)
        exported.clear()

        self.assertEqual(restored.apply("1", "reserve", "책", "B"), "conflict")
        self.assertEqual(restored.apply("2", "return", "책", "B"), "not_borrower")
        self.assertEqual(restored.apply("3", "reserve", "책", "A"), "already_requested")
        self.assertEqual(restored.apply("4", "reserve", "책", "B"), "queued")
        self.assertEqual(original.apply("5", "reserve", "책", "B"), "queued")

    def test_borrow_that_mutates_on_rejection_does_not_change_library(self):
        def bad_borrow(record, member):
            record["queue"].clear()
            return "unavailable"

        library = Library()
        library.apply("1", "reserve", "book", "A")
        before = library.snapshot()
        with patch.dict(sys.modules, {"loan_borrow": SimpleNamespace(borrow=bad_borrow)}):
            with self.assertRaisesRegex(ValueError, "borrow changed record on rejection"):
                library.apply("2", "borrow", "book", "B")
        self.assertEqual(library.snapshot(), before)


class CandidateGate(unittest.TestCase):
    def test_default_suite_needs_only_tracked_inputs(self):
        prompt, cases = runner.load_suite(None)
        self.assertIn("borrow(record, member)", prompt)
        self.assertGreaterEqual(len(cases), 2)

    def test_integration_rejection_preserves_previous_activation(self):
        source = runner.NEGATIVE
        worker = {"artifact": {"result": source}, "failure": None}
        case = {"name": "public_example", "steps": [
            {"events": [["1", "borrow", "book", "member"]], "expect": ["borrowed"]},
        ]}
        returned = b'{"results":["unavailable"],"snapshot":{},"input_unchanged":true}'

        with TemporaryDirectory() as directory:
            runs = Path(directory)
            with patch.object(runner, "load_suite", return_value=("public prompt", [case])), \
                    patch("local_ai_harness.dispatch.task_runner.work", return_value=worker) as work, \
                    patch.object(runner, "run_bounded", return_value=("0", returned)) as docker:
                rejected = runner.generate(Path("unused"), runs)
                self.assertEqual(rejected["score"], {"passed": 0, "total": 1})
                self.assertEqual(rejected["status"], "rejected")
                self.assertFalse((runs / "active.json").exists())
                work.assert_called_once()
                self.assertEqual(work.call_args.args[0]["text"], "public prompt")
                self.assertNotIn(b"expect", docker.call_args.args[1])

                docker.return_value = ("0", returned.replace(b'unavailable', b'borrowed'))
                accepted = runner.generate(Path("unused"), runs)
                self.assertEqual(accepted["status"], "accepted")
                active = (runs / "active.json").read_bytes()

                docker.return_value = ("0", returned)
                rejected_again = runner.generate(Path("unused"), runs)
                self.assertEqual(rejected_again["status"], "rejected")
                self.assertEqual((runs / "active.json").read_bytes(), active)

                negative = runner.negative_control(Path("unused"), runs)
                self.assertEqual(negative["status"], "rejected")
                self.assertEqual(negative["score"], {"passed": 0, "total": 1})
                self.assertEqual((runs / "active.json").read_bytes(), active)
                self.assertEqual(work.call_count, 3)
                self.assertTrue(all(not call.kwargs.get("include_stderr") for call in docker.call_args_list))
                self.assertEqual(runner.apply_active(runs, {"events": []})["results"], ["unavailable"])

                with patch.object(runner, "read_library", return_value=b"# changed fixed code"):
                    with self.assertRaisesRegex(runner.InputError, "fixed library changed"):
                        runner.apply_active(runs, {"events": []})

    def test_scope_violation_keeps_behavioral_score_but_never_activates(self):
        source = runner.NEGATIVE + "\nclass Library:\n    pass\n"
        worker = {"artifact": {"result": source}, "failure": None}
        case = {"name": "public_example", "steps": [
            {"events": [["1", "borrow", "book", "member"]], "expect": ["unavailable"]},
        ]}
        returned = b'{"results":["unavailable"],"snapshot":{},"input_unchanged":true}'
        with TemporaryDirectory() as directory:
            runs = Path(directory)
            with patch.object(runner, "load_suite", return_value=("public prompt", [case])), \
                    patch("local_ai_harness.dispatch.task_runner.work", return_value=worker), \
                    patch.object(runner, "run_bounded", return_value=("0", returned)):
                report = runner.generate(Path("unused"), runs)
            self.assertEqual(report["score"], {"passed": 1, "total": 1})
            self.assertEqual(report["status"], "rejected")
            self.assertIn("only define borrow", report["failure"])
            self.assertFalse((runs / "active.json").exists())

    def test_codegen_reports_the_metrics_of_a_length_limited_call(self):
        model = runner.MODEL
        answer = {"generation": {"model": model, "done_reason": "length", "prompt_eval_count": 8,
                                 "eval_count": 1536}}
        metrics = {}
        with patch("local_ai_harness.dispatch.task_runner.run_bounded", return_value=("0", b"generate\n" + json.dumps(answer).encode())):
            result = dispatch_tasks.work({"task": "codegen", "text": "Write a function."},
                                         dispatch_tasks.CRITERIA["codegen"], None, model, 11434,
                                         codegen_metrics=metrics)
        self.assertEqual(result["failure"], "generation_limit")
        self.assertEqual(metrics["calls"], 1)
        self.assertEqual(metrics["prompt_eval_count"], 8)
        self.assertEqual(metrics["eval_count"], 1536)
        self.assertEqual(metrics["options"], {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1536})
