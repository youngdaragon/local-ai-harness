import contextlib
import io
import json
import os
from time import sleep
import sys
import unittest
from unittest.mock import patch

from local_ai_harness.providers import memory_watch, transports
from tests.providers.test_gpu_queue import QueueFixture, gpu_queue_digest

GB = 2 ** 30
MODEL = "gemma4:26b-a4b-it-qat"
PLENTY = {"total_phys": 32 * GB, "avail_phys": 20 * GB, "commit_limit": 40 * GB, "avail_commit": 25 * GB,
          "pagefile_used": 3 * GB, "pagefile_size": 3 * GB}
SHORT = {**PLENTY, "avail_phys": GB // 16, "avail_commit": 4 * GB, "pagefile_used": 12 * GB, "pagefile_size": 13 * GB}
# gemma4:26b: 5 full-attention layers of 20,480 bytes a token, 25 sliding layers of 204,800 bytes a token
# for at most 1,024 tokens.
KV_1000 = 1000 * (20_480 + 204_800)


class Memory:
    """A stand-in for the system memory reading that a test sets while the model loads."""

    def __init__(self):
        self.now = PLENTY

    def __call__(self):
        return dict(self.now)


class MeasuredCalls(QueueFixture):
    def setUp(self):
        super().setUp()
        self.memory = Memory()
        reader = patch.object(memory_watch, "read", self.memory)
        reader.start()
        self.addCleanup(reader.stop)
        interval = patch.object(memory_watch, "INTERVAL", 0.02)
        interval.start()
        self.addCleanup(interval.stop)
        windows = patch.object(memory_watch, "WINDOWS", True)  # the counters are faked, so any OS can run these
        windows.start()
        self.addCleanup(windows.stop)
        self.ollama.tags = [{"name": MODEL, "digest": gpu_queue_digest(MODEL), "size": 10 * GB}]

    def loading(self, path, body):
        """Answer like Ollama loading a model: /api/ps lists nothing until the load is done."""
        self.assertEqual(self.ollama.loaded, [])
        self.memory.now = SHORT
        sleep(0.3)
        self.memory.now = PLENTY
        self.ollama.loaded = [{"name": MODEL, "size": 11 * GB, "size_vram": 4 * GB}]
        return {"model": body["model"], "done": True, "done_reason": "stop", "response": "hello"}

    def run_worker(self, num_ctx=1000):
        payload = json.dumps({"model": MODEL, "prompt": "x", "stream": False, "keep_alive": "2m",
                              "options": {"num_ctx": num_ctx}}).encode()
        stdin = io.TextIOWrapper(io.BytesIO(payload))
        stdout = io.StringIO()
        with patch.object(sys, "argv", ["transports", str(self.ollama.port), MODEL, "generate"]), \
                patch.object(sys, "stdin", stdin), contextlib.redirect_stdout(stdout):
            transports.ollama_worker()
        return json.loads(stdout.getvalue().splitlines()[-1])

    def test_memory_low_while_the_model_loads_is_recorded_though_ps_does_not_list_it(self):
        self.ollama.reply = self.loading
        reply = self.run_worker()
        self.assertEqual(reply["generation"]["response"], "hello")
        memory = reply["gpu_queue"]["memory"]
        self.assertEqual(memory["status"], "measured")
        self.assertEqual(memory["during"]["min_avail_phys"], SHORT["avail_phys"])
        self.assertEqual(memory["during"]["min_avail_commit"], SHORT["avail_commit"])
        self.assertEqual(memory["during"]["max_pagefile_used"], SHORT["pagefile_used"])
        self.assertEqual(memory["during"]["max_pagefile_size"], SHORT["pagefile_size"])
        self.assertGreater(memory["during"]["samples"], 2)

    def test_the_estimate_counts_the_model_file_and_the_kv_cache_for_num_ctx(self):
        self.ollama.reply = self.loading
        memory = self.run_worker(num_ctx=1000)["gpu_queue"]["memory"]
        self.assertEqual(memory["before"], PLENTY)
        self.assertEqual(memory["estimate"], {"model_bytes": 10 * GB, "num_ctx": 1000, "kv_bytes": KV_1000,
                                              "need_bytes": 10 * GB + KV_1000, "shortfall_bytes": 0})
        [(path, _)] = self.ollama.calls  # the measurement sends Ollama no request of its own
        self.assertEqual(path, "/api/generate")

    def test_the_shortfall_is_the_need_beyond_the_free_ram_before_loading(self):
        self.ollama.reply = self.loading
        self.memory.now = {**PLENTY, "avail_phys": 6 * GB}
        estimate = self.run_worker()["gpu_queue"]["memory"]["estimate"]
        self.assertEqual(estimate["shortfall_bytes"], 4 * GB + KV_1000)

    def test_after_the_call_the_used_ram_is_compared_with_the_estimate(self):
        self.ollama.reply = self.loading
        after = self.run_worker()["gpu_queue"]["memory"]["after"]
        # Only the counters: an /api/ps query here would hold the slot and the caller's time after the reply.
        self.assertEqual(after.keys(), {"avail_phys", "avail_commit", "pagefile_used", "pagefile_size", "used_phys",
                                        "need_minus_used"})
        self.assertEqual(after["used_phys"], PLENTY["avail_phys"] - SHORT["avail_phys"])
        self.assertEqual(after["need_minus_used"], 10 * GB + KV_1000 - after["used_phys"])
        self.assertEqual(after["avail_phys"], PLENTY["avail_phys"])

    def test_a_failing_reading_leaves_the_call_unchanged(self):
        def broken():
            raise OSError("no reading")

        self.ollama.reply = self.loading
        with patch.object(memory_watch, "read", broken):
            reply = self.run_worker()
        self.assertEqual(reply["generation"]["response"], "hello")
        self.assertEqual(reply["gpu_queue"]["memory"]["status"], "failed")

    def test_the_reading_before_the_request_is_not_counted_as_during_it(self):
        readings = iter([SHORT])
        self.ollama.reply = self.loading
        with patch.object(memory_watch, "read", lambda: dict(next(readings, PLENTY))):
            memory = self.run_worker()["gpu_queue"]["memory"]
        self.assertEqual(memory["before"], SHORT)
        self.assertEqual(memory["during"]["min_avail_phys"], PLENTY["avail_phys"])

    def late_reading(self, outcome):
        """Run the worker while the sampler's reading starts during the request and ends after the reply."""
        from threading import Event, Timer
        first, entered, release = Event(), Event(), Event()

        def slow():
            if not first.is_set():
                first.set()  # the reading before the request
                return dict(PLENTY)
            if entered.is_set():
                return dict(PLENTY)  # the reading after the call
            entered.set()
            release.wait(5)
            return outcome()

        def reply_once_reading(path, body):
            self.assertTrue(entered.wait(5))
            Timer(0.3, release.set).start()  # the reading ends after this reply has reached the worker
            return {"model": body["model"], "done": True, "done_reason": "stop", "response": "hello"}

        self.ollama.reply = reply_once_reading
        with patch.object(memory_watch, "read", slow), patch.object(memory_watch, "INTERVAL", 0.01):
            return self.run_worker()["gpu_queue"]["memory"]

    def test_a_reading_that_ends_after_the_request_is_not_counted(self):
        memory = self.late_reading(lambda: dict(SHORT))
        self.assertEqual(memory["status"], "measured")
        self.assertEqual(memory["during"]["samples"], 0)

    def test_a_reading_that_fails_after_the_request_ended_is_not_a_failure(self):
        def fails():
            raise OSError("late")

        memory = self.late_reading(fails)
        self.assertEqual(memory["status"], "measured")
        self.assertEqual(memory["during"]["samples"], 0)

    def test_a_request_shorter_than_one_interval_has_no_reading_during_it(self):
        self.ollama.reply = lambda path, body: {"model": body["model"], "done": True, "done_reason": "stop",
                                                "response": "hello"}
        with patch.object(memory_watch, "INTERVAL", 30):
            memory = self.run_worker()["gpu_queue"]["memory"]
        self.assertEqual(memory["during"], {"samples": 0, "min_avail_phys": None, "min_avail_commit": None,
                                            "max_pagefile_used": None, "max_pagefile_size": None})
        self.assertIsNone(memory["after"]["used_phys"])
        self.assertIsNone(memory["after"]["need_minus_used"])

    def test_a_reading_that_fails_during_the_call_is_reported_as_such(self):
        readings = iter([PLENTY])

        def failing():
            value = next(readings, None)
            if value is None:
                raise ValueError("bad counter")
            return dict(value)

        self.ollama.reply = self.loading
        with patch.object(memory_watch, "read", failing):
            reply = self.run_worker()
        self.assertEqual(reply["generation"]["response"], "hello")
        self.assertEqual(reply["gpu_queue"]["memory"], {"status": "failed", "stage": "during", "error": "ValueError"})

    def test_a_sampler_that_cannot_start_or_stop_leaves_the_call_unchanged(self):
        class Broken:
            def __init__(self, *_, **__):
                pass

            def start(self):
                raise RuntimeError("no thread")

        class Unjoinable(Broken):
            def start(self):
                pass

            def join(self, *_):
                raise OSError("no join")

        for thread in (Broken, Unjoinable):
            with self.subTest(thread=thread.__name__):
                self.ollama.reply = self.loading
                self.ollama.loaded = []
                with patch.object(memory_watch, "Thread", thread):
                    reply = self.run_worker()
                self.assertEqual(reply["generation"]["response"], "hello")
                self.assertEqual(reply["gpu_queue"]["memory"]["status"], "failed")

    def test_a_model_size_that_is_not_a_byte_count_is_left_out(self):
        self.ollama.reply = self.loading
        self.ollama.tags[0]["size"] = 1.5e300
        estimate = self.run_worker()["gpu_queue"]["memory"]["estimate"]
        self.assertIsNone(estimate["model_bytes"])
        self.assertIsNone(estimate["need_bytes"])
        self.ollama.tags[0]["size"] = 10 ** 1000  # an integer too long to be a file size
        self.ollama.loaded = []
        self.assertIsNone(self.run_worker()["gpu_queue"]["memory"]["estimate"]["model_bytes"])

    def test_the_record_fits_in_the_room_consumers_allow_for_it(self):
        big = 2 ** 64 - 1
        reading = {key: big for key in PLENTY}
        record = {"status": "measured", "interval_s": 0.5, "before": reading,
                  "estimate": {key: big for key in ("model_bytes", "num_ctx", "kv_bytes", "need_bytes",
                                                    "shortfall_bytes")},
                  "during": {key: big for key in ("samples", "min_avail_phys", "min_avail_commit",
                                                  "max_pagefile_used", "max_pagefile_size")},
                  "after": {key: -big for key in ("avail_phys", "avail_commit", "pagefile_used", "pagefile_size",
                                                  "used_phys", "need_minus_used")}}
        self.assertLess(len(json.dumps({"memory": record})), memory_watch.RECORD_LIMIT)

    def test_without_windows_the_measurement_is_skipped_and_says_so(self):
        self.ollama.reply = self.loading
        with patch.object(memory_watch, "WINDOWS", False):
            reply = self.run_worker()
        self.assertEqual(reply["generation"]["response"], "hello")
        self.assertEqual(reply["gpu_queue"]["memory"], {"status": "skipped", "reason": "not_windows"})

    def test_a_failed_generation_still_reports_the_memory_seen_while_it_ran(self):
        def refused(path, body):
            self.memory.now = SHORT
            sleep(0.1)
            return 500

        self.ollama.reply = refused
        reply = self.run_worker()
        self.assertEqual(reply["failure"], "http_500")
        self.assertEqual(reply["gpu_queue"]["memory"]["during"]["min_avail_phys"], SHORT["avail_phys"])


@unittest.skipUnless(os.name == "nt", "the worker process measures, and so adds its record, only on Windows")
class ReplyRoom(QueueFixture):
    def test_a_log_check_reply_that_fit_before_the_record_still_fits(self):
        from local_ai_harness.log_analysis import ask_ollama
        from local_ai_harness.providers.transports import HTTP_LIMIT
        self.ollama.tags = [{"name": "gemma3:1b", "digest": gpu_queue_digest("gemma3:1b"), "size": 806 * 2 ** 20}]
        answer = {"model": "gemma3:1b", "done": True, "done_reason": "stop", "prompt_eval_count": 10,
                  "eval_count": 5, "response": json.dumps({"decision": "OK", "evidence_lines": [3]})}
        # Pad the Ollama reply to just under the limit the worker allows it.
        room = HTTP_LIMIT - len(json.dumps({**answer, "pad": ""}, separators=(",", ":"))) - 200
        self.ollama.reply = lambda path, body: {**answer, "pad": "x" * room}
        metrics, verified = ask_ollama("gemma3:1b", self.ollama.port, 30, {"records": [[3, "OK"]]}, "OK", [3])
        self.assertTrue(verified, metrics)


class KvEstimate(unittest.TestCase):
    def test_sliding_layers_hold_at_most_their_window(self):
        self.assertEqual(memory_watch.kv_bytes(MODEL, 8192), 8192 * 20_480 + 1024 * 204_800)

    def test_a_model_without_a_known_layout_has_no_kv_estimate(self):
        self.assertIsNone(memory_watch.kv_bytes("qwen3.5:4b", 8192))


@unittest.skipUnless(os.name == "nt", "reads Windows memory counters")
class WindowsReading(unittest.TestCase):
    def test_the_reading_reports_physical_commit_and_page_file_bytes(self):
        reading = memory_watch.read()
        self.assertEqual(reading.keys(), {"total_phys", "avail_phys", "commit_limit", "avail_commit",
                                          "pagefile_used", "pagefile_size"})
        self.assertTrue(all(type(value) is int and value >= 0 for value in reading.values()))
        self.assertLess(reading["avail_phys"], reading["total_phys"])
        self.assertLessEqual(reading["avail_commit"], reading["commit_limit"])
        self.assertLessEqual(reading["pagefile_used"], reading["pagefile_size"])
