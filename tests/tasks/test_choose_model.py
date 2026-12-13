"""choose() runs on qwen3.5:4b unless the caller picks gemma4:26b-a4b-it-qat for that run."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from local_ai_harness import cli
from local_ai_harness.tasks import workloads
from local_ai_harness.tasks.workloads import AssignRequest, run_workload
from tests.tasks import test_choose_injection as shared

LARGE = "gemma4:26b-a4b-it-qat"


class ChooseModel(unittest.TestCase):
    # Reuse the shared-path fixtures without running ChooseInjection's own tests a second time.
    setUp, write = shared.ChooseInjection.setUp, shared.ChooseInjection.write

    def cases(self):
        cases = shared.ChooseInjection.cases(self)
        cases["assign"] = ({"rules.json": json.dumps({"support": ["printers"], "design": ["posters"]})},
                           AssignRequest(rules=self.root / "rules.json", text="my printer is jammed"),
                           None, ("support", "my printer is jammed"), ["support"])
        return cases

    def models_used(self, request, choice, quote):
        models = []

        def generate(port, model, *_, metrics, **__):
            models.append(model)
            metrics["calls"] = 1
            return json.dumps({"choice": choice, "evidence": quote}), None, 0
        with patch.object(workloads, "generate", side_effect=generate), \
                patch("local_ai_harness.guards.model.ask_json", side_effect=shared.guard_marking()):
            payload = run_workload(request=request).payload
        return models, payload

    def test_every_choose_path_keeps_qwen_unless_26b_is_picked(self):
        for name, (files, request, _, (choice, quote), expected) in self.cases().items():
            with self.subTest(name):
                self.write(files)
                models, payload = self.models_used(request, choice, quote)
                self.assertEqual(models, ["qwen3.5:4b"])
                self.assertEqual(payload["result"], expected)
                models, payload = self.models_used(replace(request, model=LARGE), choice, quote)
                self.assertEqual(models, [LARGE])
                self.assertEqual(payload["result"], expected)

    def test_another_model_is_refused_before_any_call(self):
        files, request, _, (choice, quote), _ = self.cases()["assign"]
        self.write(files)
        models, payload = self.models_used(replace(request, model="gemma4:12b"), choice, quote)
        self.assertEqual((models, payload), ([], {"error": "model_unapproved", "model_calls": 0}))


class ChooseModelOption(unittest.TestCase):
    COMMANDS = {
        "reconcile": ["--orders", "o.csv", "--payments", "p.csv"],
        "dedup": ["--input", "c.csv"],
        "search": ["--root", ".", "--term", "t"],
        "impact": ["--root", ".", "--config", "c.json", "--key", "k", "--new", "1"],
        "assign": ["--rules", "r.json", "--text", "t"],
        "report": ["--input", "a.csv", "--period", "Q1"],
    }

    def test_model_defaults_to_qwen_and_accepts_only_the_two_choose_models(self):
        parser = cli.build_parser()
        for command, required in self.COMMANDS.items():
            with self.subTest(command):
                self.assertEqual(parser.parse_args([command, *required]).model, "qwen3.5:4b")
                self.assertEqual(parser.parse_args([command, *required, "--model", LARGE]).model, LARGE)
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    parser.parse_args([command, *required, "--model", "gemma4:12b"])

    def test_minutes_has_no_model_option(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            cli.build_parser().parse_args(["minutes", "--transcript", "t.txt", "--model", LARGE])


if __name__ == "__main__":
    unittest.main()
