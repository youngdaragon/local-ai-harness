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
        self.assertEqual((after["ollama_size"], after["ollama_vram"], after["ollama_ram"]),
                         (11 * GB, 4 * GB, 7 * GB))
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
