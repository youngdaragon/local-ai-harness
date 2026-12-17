"""Laya answers a choice question about an image or a recording, through a stand-in Laya."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

FAKE_LAYA = '''
import json, os

class Router:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def preload(self, names):
        with open(os.environ["FAKE_LAYA_CALLS"], "a", encoding="utf-8") as calls:
            calls.write(json.dumps({"preload": names, "offline": os.environ["HF_HUB_OFFLINE"]}) + "\\n")
        return self

    def predict(self, state, questions, **kwargs):
        print("vega: 16 torch threads on CPU")  # vegaml writes this notice to stdout
        with open(os.environ["FAKE_LAYA_CALLS"], "a", encoding="utf-8") as calls:
            if os.environ["HF_HUB_OFFLINE"] == "0":
                media = {key: __import__("pathlib").Path(path).read_bytes()[:4].hex() for key, path in kwargs.items()}
                calls.write(json.dumps({"warm": media}) + "\\n")
                return {"answers": {"answer": {}}}
            calls.write(json.dumps({"state": state, "questions": questions, "kwargs": kwargs,
                                    "router": self.kwargs, "offline": os.environ["HF_HUB_OFFLINE"]}) + "\\n")
        answer = {"choice": "vertical", "answer_confidence": 0.41, "probabilities": {"vertical": 0.41},
                  "prediction_set": ["vertical"], "abstain": False, "route": "auto",
                  "route_reason": "conformal singleton, not abstaining"}
        out = {"answers": {"answer": answer}, "modality": "image", "calibrated": False,
               "routing": {"model": "vega", "reason": "image input"}}
        if "audio" in kwargs:
            out.update(modality="audio", transcript="please refund the order", asr="whisper")
        return out
'''

OPTIONS = {"vertical": "text runs top to bottom", "horizontal": "text runs left to right"}


class MediaJudgment(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.root = Path(self.directory.name)
        package = self.root / "laya" / "laya"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(FAKE_LAYA, encoding="utf-8")
        self.calls = self.root / "calls.jsonl"
        self.image = self.root / "page.png"
        self.image.write_bytes(b"\x89PNG stand-in")
        self.audio = self.root / "voice.wav"
        self.audio.write_bytes(b"RIFF stand-in")
        environment = {"HARNESS_LAYA_ROOT": str(self.root), "FAKE_LAYA_CALLS": str(self.calls)}
        self.environment = patch.dict(os.environ, environment)
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.directory.cleanup()

    def recorded(self):
        return [json.loads(line) for line in self.calls.read_text(encoding="utf-8").splitlines()]

    def test_image_answer_is_returned_unchanged_and_marked_uncalibrated(self):
        from local_ai_harness.api import judge_media

        result = judge_media(image=self.image, question="Which way does the text run?", options=OPTIONS)

        self.assertEqual(result.exit_code, 0, result.payload)
        self.assertEqual(result.payload["result"], {
            "media": "image", "choice": "vertical", "answer_confidence": 0.41, "calibrated": False,
            "route": "auto", "route_reason": "conformal singleton, not abstaining",
            "prediction_set": ["vertical"], "abstain": False,
            "model": "vega", "modality": "image",
        })
        self.assertEqual(result.payload["model_calls"], 1)
        self.assertIsInstance(result.payload["elapsed_ms"], int)
        [call] = self.recorded()
        self.assertIsNone(call["state"])
        self.assertEqual(call["kwargs"], {"image": str(self.image.resolve())})
        self.assertEqual(call["questions"], {"answer": {
            "type": "choice", "instructions": "Which way does the text run?", "criteria": OPTIONS}})
        self.assertEqual(call["router"], {"device": "cpu"})
        self.assertEqual(call["offline"], "1")

    def test_audio_answer_carries_the_transcript(self):
        from local_ai_harness.api import judge_media

        result = judge_media(audio=self.audio, question="What does the speaker ask for?",
                             options={"refund": "money back", "silence": "no speech"})

        self.assertEqual(result.exit_code, 0, result.payload)
        self.assertEqual(result.payload["result"]["media"], "audio")
        self.assertEqual(result.payload["result"]["transcript"], "please refund the order")
        self.assertEqual(result.payload["result"]["modality"], "audio")
        self.assertEqual(self.recorded()[0]["kwargs"], {"audio": str(self.audio.resolve())})

    def test_cli_prints_the_api_payload(self):
        from local_ai_harness.api import judge_media
        from local_ai_harness.cli import main

        stdout = StringIO()
        with redirect_stdout(stdout):
            code = main(["judge-media", "--image", str(self.image), "--question", "Which way does the text run?",
                         "--option", "vertical=text runs top to bottom",
                         "--option", "horizontal=text runs left to right"])
        printed = json.loads(stdout.getvalue())
        expected = judge_media(image=self.image, question="Which way does the text run?", options=OPTIONS)
        self.assertEqual(code, 0)
        printed.pop("elapsed_ms")
        expected.payload.pop("elapsed_ms")
        self.assertEqual(printed, expected.payload)

    def test_invalid_requests_do_not_start_laya(self):
        from local_ai_harness.api import judge_media

        cases = [
            ({"question": "q", "options": OPTIONS}, "media_required"),
            ({"image": self.image, "audio": self.audio, "question": "q", "options": OPTIONS}, "media_required"),
            ({"image": self.root / "absent.png", "question": "q", "options": OPTIONS}, "unreadable_input"),
            ({"image": self.root, "question": "q", "options": OPTIONS}, "unreadable_input"),
            ({"image": self.image, "question": " ", "options": OPTIONS}, "question_required"),
            ({"image": self.image, "question": "q", "options": {"only": "one"}}, "options_invalid"),
            ({"image": self.image, "question": "q", "options": {"": "a", "b": "b"}}, "options_invalid"),
            ({"image": self.image, "question": "q", "options": {"a": 1, "b": "b"}}, "options_invalid"),
        ]
        for arguments, error in cases:
            with self.subTest(error=error):
                result = judge_media(**arguments)
                self.assertEqual((result.exit_code, result.payload["error"]), (1, error))
        for error in (PermissionError("denied"), ValueError("embedded null")):
            with self.subTest(error=type(error).__name__), patch.object(Path, "is_file", side_effect=error):
                result = judge_media(image=self.image, question="q", options=OPTIONS)
                self.assertEqual((result.exit_code, result.payload["error"]), (1, "unreadable_input"))
        self.assertFalse(self.calls.exists())

    def test_cli_rejects_an_option_without_a_description(self):
        from local_ai_harness.cli import main

        stdout = StringIO()
        with redirect_stdout(stdout):
            code = main(["judge-media", "--image", str(self.image), "--question", "q",
                         "--option", "vertical", "--option", "horizontal=left to right"])
        self.assertEqual((code, json.loads(stdout.getvalue())["error"]), (1, "options_invalid"))

    def test_laya_failure_is_reported_as_an_error(self):
        from local_ai_harness.api import judge_media

        (self.root / "laya" / "laya" / "__init__.py").write_text("raise ImportError('no vegaml')\n", encoding="utf-8")
        result = judge_media(image=self.image, question="q", options=OPTIONS)
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(result.payload["error"], "laya_unavailable")
        self.assertEqual(result.payload["failure"], "ImportError")

    def test_media_child_refuses_video(self):
        from local_ai_harness.providers import route_laya

        with self.assertRaises(ValueError):
            route_laya.predict_media({"media": "video", "path": str(self.image), "question": "q", "options": OPTIONS})

    def test_media_preload_downloads_the_vega_reader_online(self):
        from local_ai_harness.providers import route_laya

        route_laya.router.cache_clear()
        sys.modules.pop("laya", None)
        try:
            stdout = StringIO()
            with patch.object(sys, "argv", ["route_laya.py", "--preload-media"]), redirect_stdout(stdout), \
                 patch.object(sys, "path", list(sys.path)):
                self.assertEqual(route_laya.main(), 0)
            self.assertEqual(self.recorded(), [{"preload": ["vega"], "offline": "0"},
                                               {"warm": {"image": "89504e47"}}, {"warm": {"audio": "52494646"}}])
            self.assertIn("vega", json.loads(stdout.getvalue())["checkpoint"])
        finally:
            route_laya.router.cache_clear()
            sys.modules.pop("laya", None)
            os.environ.pop("HF_HUB_OFFLINE", None)


if __name__ == "__main__":
    unittest.main()
