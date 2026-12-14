import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from local_ai_harness.paths import ROOT
from local_ai_harness.providers import gpu_queue
from tests.support.fake_ollama import FakeOllama

HOLDER = """
import sys
from local_ai_harness.providers import gpu_queue
with gpu_queue.slot(sys.argv[1], int(sys.argv[2]), role="hold for test"):
    print("held", flush=True)
    sys.stdin.readline()
"""


class QueueFixture(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.queue = Path(directory.name)
        env = patch.dict(os.environ, {"HARNESS_GPU_QUEUE": str(self.queue)})
        env.start()
        self.addCleanup(env.stop)
        self.ollama = FakeOllama(self)

    def hold(self, model="gemma4:12b"):
        """Hold the GPU slot from another process until the returned release() is called."""
        process = subprocess.Popen(
            [sys.executable, "-c", HOLDER, model, str(self.ollama.port)], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
        self.assertEqual(process.stdout.readline().strip(), "held")

        def release():
            if process.poll() is None:
                process.stdin.write("\n")
                process.stdin.flush()
                process.wait(10)
            process.stdin.close()
            process.stdout.close()

        self.addCleanup(release)
        return process, release

    def events(self):
        path = self.queue / "events.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]



class GpuQueue(QueueFixture):
    def test_a_second_process_waits_and_fails_with_a_clear_reason_after_the_wait_limit(self):
        holder, _ = self.hold()
        with self.assertRaises(gpu_queue.GpuQueueTimeout) as caught:
            with gpu_queue.slot("qwen3.5:4b", self.ollama.port, role="test", wait=0.3):
                self.fail("acquired a held slot")
        self.assertEqual(str(caught.exception), "gpu_queue_timeout")
        info = caught.exception.info
        self.assertGreaterEqual(info["wait_ms"], 250)
        self.assertEqual(info["holder"]["pid"], holder.pid)
        self.assertEqual(info["holder"]["model"], "gemma4:12b")
        self.assertIn("timeout", [event["event"] for event in self.events() if event["pid"] == os.getpid()])

    def test_status_shows_the_holder_and_the_waiting_request(self):
        holder, release = self.hold()
        seen = {}

        def observe():
            seen.update(gpu_queue.status())

        with patch.object(gpu_queue, "POLL_SECONDS", 0.05), \
                patch.object(gpu_queue, "_waiting_hook", observe, create=True):
            with self.assertRaises(gpu_queue.GpuQueueTimeout):
                with gpu_queue.slot("qwen3.5:4b", self.ollama.port, role="waiting test", wait=0.2):
                    pass
        self.assertTrue(seen["locked"])
        self.assertEqual(seen["holder"]["pid"], holder.pid)
        self.assertEqual([(entry["pid"], entry["model"]) for entry in seen["waiting"]],
                         [(os.getpid(), "qwen3.5:4b")])
        release()
        self.assertEqual(gpu_queue.status(), {"locked": False, "holder": None, "waiting": []})

    def test_a_waiter_that_gets_the_slot_is_no_longer_listed_as_waiting(self):
        _, release = self.hold()
        with patch.object(gpu_queue, "_waiting_hook", release, create=True):
            with gpu_queue.slot("gemma4:12b", self.ollama.port, role="test", wait=10):
                state = gpu_queue.status()
        self.assertEqual((state["holder"]["pid"], state["waiting"]), (os.getpid(), []))

    def test_a_slot_freed_after_the_wait_limit_is_not_taken(self):
        _, release = self.hold()
        with patch.object(gpu_queue, "POLL_SECONDS", 1), patch.object(gpu_queue, "_waiting_hook", release, create=True):
            with self.assertRaises(gpu_queue.GpuQueueTimeout):
                with gpu_queue.slot("gemma4:12b", self.ollama.port, role="test", wait=0.1):
                    self.fail("ran after the wait limit")
        self.assertEqual(self.ollama.calls, [])

    def test_a_relative_queue_folder_is_refused(self):
        with patch.dict(os.environ, {"HARNESS_GPU_QUEUE": ".runs/gpu"}):
            with self.assertRaises(gpu_queue.UpstreamFailure) as caught:
                with gpu_queue.slot("gemma4:12b", self.ollama.port, role="test"):
                    self.fail("ran with a relative queue folder")
        self.assertEqual(str(caught.exception), "invalid_gpu_queue")

    def test_the_slot_is_acquired_once_the_holder_releases_and_the_wait_is_recorded(self):
        _, release = self.hold()
        with patch.object(gpu_queue, "_waiting_hook", release, create=True):
            with gpu_queue.slot("gemma4:12b", self.ollama.port, role="test", wait=10) as info:
                self.assertEqual(info["device"], "gpu")
                self.assertGreaterEqual(info["wait_ms"], 0)
                self.assertTrue(gpu_queue.status()["locked"])
        mine = [event["event"] for event in self.events() if event["pid"] == os.getpid()]
        self.assertEqual(mine, ["wait", "acquired", "released"])
        self.assertFalse(gpu_queue.status()["locked"])

    def test_other_gpu_models_are_unloaded_before_a_different_model_runs(self):
        self.ollama.loaded = [
            {"name": "qwen3.5:4b", "model": "qwen3.5:4b", "size_vram": 3_000_000_000},
            {"name": "gemma4:12b", "model": "gemma4:12b", "size_vram": 6_000_000_000},
            {"name": "gemma3:1b", "model": "gemma3:1b", "size_vram": 0},
        ]
        with gpu_queue.slot("gemma4:12b", self.ollama.port, role="test") as info:
            self.assertEqual(info["unloaded"], ["qwen3.5:4b"])
        self.assertEqual(self.ollama.calls, [("/api/generate", {"model": "qwen3.5:4b", "keep_alive": 0})])

    def test_a_model_that_stays_in_vram_stops_the_call(self):
        self.ollama.loaded = [{"name": "qwen3.5:4b", "size_vram": 3_000_000_000}]
        self.ollama.unload_works = False
        with patch.object(gpu_queue, "UNLOAD_SECONDS", 0.3):
            with self.assertRaises(gpu_queue.UpstreamFailure) as caught:
                with gpu_queue.slot("gemma4:12b", self.ollama.port, role="test"):
                    self.fail("ran beside another GPU model")
        self.assertEqual(str(caught.exception), "gpu_unload_failed")
        self.assertFalse(gpu_queue.status()["locked"])

    def test_a_model_that_appears_while_settling_stops_the_call(self):
        self.ollama.loaded = [{"name": "qwen3.5:4b", "size_vram": 3_000_000_000}]
        original = self.ollama.reply

        def unload_then_load_another(path, body):
            self.ollama.loaded.append({"name": "bonsai-2:27b", "size_vram": 5_000_000_000})
            return original(path, body)

        self.ollama.reply = unload_then_load_another
        with patch.object(gpu_queue, "UNLOAD_SECONDS", 0.3):
            with self.assertRaises(gpu_queue.UpstreamFailure) as caught:
                with gpu_queue.slot("gemma4:12b", self.ollama.port, role="test"):
                    self.fail("ran beside another GPU model")
        self.assertEqual(str(caught.exception), "gpu_unload_failed")

    def test_a_gpu_state_without_vram_sizes_stops_the_call(self):
        self.ollama.loaded = [{"name": "qwen3.5:4b"}]
        with self.assertRaises(gpu_queue.UpstreamFailure) as caught:
            with gpu_queue.slot("gemma4:12b", self.ollama.port, role="test"):
                self.fail("ran without knowing what holds VRAM")
        self.assertEqual(str(caught.exception), "gpu_state_unavailable")

    def test_an_unreadable_gpu_state_stops_the_call(self):
        self.ollama.ps_status = 500
        with self.assertRaises(gpu_queue.UpstreamFailure) as caught:
            with gpu_queue.slot("gemma4:12b", self.ollama.port, role="test"):
                self.fail("ran without knowing what holds VRAM")
        self.assertEqual(str(caught.exception), "gpu_state_unavailable")

    def slow_ps(self, answers):
        """A fetch whose /api/ps answers in turn: TimeoutError is raised, a list is returned as the loaded models."""
        asked = []

        def fetch(method, port, path, payload=None, *, timeout):
            asked.append((path, timeout))
            if path == "/api/ps":
                answer = answers.pop(0) if answers else TimeoutError("timed out")
                if isinstance(answer, Exception):
                    raise answer
                return {"models": answer}
            return {}
        return fetch, asked

    def test_a_gpu_state_that_times_out_while_a_large_model_unloads_is_asked_again(self):
        large = {"name": "gemma4:26b-a4b-it-qat", "size_vram": 3_900_000_000}
        # Ollama 0.40.22 left /api/ps unanswered for over 3 s right after gemma4:26b-a4b-it-qat ran.
        fetch, asked = self.slow_ps([TimeoutError("timed out"), [large], TimeoutError("timed out"), []])
        with gpu_queue.slot("gemma4:12b", 11434, role="test", fetch=fetch) as info:
            self.assertEqual(info["unloaded"], ["gemma4:26b-a4b-it-qat"])
        self.assertEqual([path for path, _ in asked],
                         ["/api/ps", "/api/ps", "/api/generate", "/api/ps", "/api/ps"])

    def test_a_gpu_state_that_keeps_timing_out_stops_the_call_at_the_unload_deadline(self):
        fetch, asked = self.slow_ps([])
        with patch.object(gpu_queue, "UNLOAD_SECONDS", 0.3):
            with self.assertRaises(gpu_queue.UpstreamFailure) as caught:
                with gpu_queue.slot("gemma4:12b", 11434, role="test", fetch=fetch):
                    self.fail("ran without knowing what holds VRAM")
        self.assertEqual(str(caught.exception), "gpu_state_unavailable")
        self.assertGreater(len(asked), 1)
        # A repeat may not wait past the deadline that bounds the whole unload.
        self.assertTrue(all(0 < timeout <= 0.3 for _, timeout in asked[1:]))
        self.assertFalse(gpu_queue.status()["locked"])

    def test_a_cpu_model_does_not_wait_for_the_gpu(self):
        self.hold()
        with gpu_queue.slot("gemma3:1b", self.ollama.port, role="test", wait=0.1) as info:
            self.assertEqual(info, {"device": "cpu", "wait_ms": 0, "unloaded": []})
        self.assertEqual(self.ollama.calls, [])

    def test_placement_sets_cpu_only_and_a_short_keep_alive(self):
        cpu = gpu_queue.place("gemma3:1b", {"model": "gemma3:1b", "options": {"num_ctx": 1024}})
        gpu = gpu_queue.place("gemma4:12b", {"model": "gemma4:12b", "options": {"num_ctx": 4096}})
        self.assertEqual(cpu["options"], {"num_ctx": 1024, "num_gpu": 0})
        self.assertEqual(gpu["options"], {"num_ctx": 4096})
        self.assertEqual(cpu["keep_alive"], gpu_queue.KEEP_ALIVE)
        self.assertEqual(gpu["keep_alive"], gpu_queue.KEEP_ALIVE)
        self.assertEqual(gpu_queue.PLACEMENT["qwen3-embedding:0.6b"]["device"], "cpu")

    def test_the_wait_limit_comes_from_the_environment(self):
        with patch.dict(os.environ, {"HARNESS_GPU_WAIT_SECONDS": "0.2"}):
            self.assertEqual(gpu_queue.wait_limit(), 0.2)
        for invalid in ("0", "-1", "nan", "x"):
            with patch.dict(os.environ, {"HARNESS_GPU_WAIT_SECONDS": invalid}):
                with self.assertRaises(gpu_queue.UpstreamFailure):
                    gpu_queue.wait_limit()



class QueuedCalls(QueueFixture):
    """Every harness Ollama call passes through the queue and its placement."""

    def generation(self, path, body):
        return {"model": body["model"], "done": True, "done_reason": "stop", "prompt_eval_count": 10,
                "eval_count": 5, "response": "hello", "message": {"content": "hello"}}

    def test_task_generation_waits_for_the_gpu_and_records_the_wait(self):
        from local_ai_harness.dispatch.task_runner import generate
        self.ollama.tags = [{"name": "gemma4:12b", "digest": gpu_queue_digest("gemma4:12b")}]
        self.ollama.reply = self.generation
        self.hold("qwen3.5:4b")
        metrics = {}
        with patch.dict(os.environ, {"HARNESS_GPU_WAIT_SECONDS": "0.3"}):
            content, failure, _ = generate(self.ollama.port, "gemma4:12b", "generate", {"prompt": "hi"}, 16, 512,
                                           metrics=metrics)
        self.assertEqual((content, failure), (None, "gpu_queue_timeout"))
        self.assertEqual(metrics["calls"], 0)
        self.assertGreaterEqual(metrics["gpu_queue"]["wait_ms"], 250)
        self.assertEqual(self.ollama.calls, [])

    def test_task_generation_sends_a_short_keep_alive(self):
        from local_ai_harness.dispatch.task_runner import generate
        self.ollama.tags = [{"name": "gemma4:12b", "digest": gpu_queue_digest("gemma4:12b")}]
        self.ollama.reply = self.generation
        metrics = {}
        content, failure, _ = generate(self.ollama.port, "gemma4:12b", "generate", {"prompt": "hi"}, 16, 512,
                                       metrics=metrics)
        self.assertEqual((content, failure), ("hello", None))
        queue = dict(metrics["gpu_queue"])
        self.assertIn(queue.pop("memory")["status"], ("measured", "skipped"))  # readings vary from run to run
        self.assertEqual(queue, {"device": "gpu", "wait_ms": 0, "unloaded": []})
        [(path, body)] = self.ollama.calls
        self.assertEqual(body["keep_alive"], gpu_queue.KEEP_ALIVE)
        self.assertNotIn("num_gpu", body["options"])

    def test_log_verification_runs_the_small_model_on_the_cpu_without_waiting(self):
        from local_ai_harness.log_analysis import ask_ollama
        self.ollama.tags = [{"name": "gemma3:1b", "digest": gpu_queue_digest("gemma3:1b")}]
        self.ollama.reply = lambda path, body: {
            "model": body["model"], "done": True, "done_reason": "stop", "prompt_eval_count": 10,
            "eval_count": 5, "response": json.dumps({"decision": "OK", "evidence_lines": [3]})}
        self.hold("gemma4:12b")
        metrics, verified = ask_ollama("gemma3:1b", self.ollama.port, 30, {"records": [[3, "OK"]]}, "OK", [3])
        self.assertTrue(verified, metrics)
        self.assertEqual(metrics["gpu_queue"]["device"], "cpu")
        [(path, body)] = self.ollama.calls
        self.assertEqual(body["options"]["num_gpu"], 0)
        self.assertEqual(body["keep_alive"], gpu_queue.KEEP_ALIVE)

    def test_running_the_transport_worker_directly_still_waits_for_the_slot(self):
        from local_ai_harness.paths import module_command
        from local_ai_harness.providers.transports import run_bounded
        self.ollama.tags = [{"name": "gemma4:12b", "digest": gpu_queue_digest("gemma4:12b")}]
        self.ollama.reply = self.generation
        self.hold("qwen3.5:4b")
        payload = json.dumps({"model": "gemma4:12b", "prompt": "x", "stream": False,
                              "keep_alive": gpu_queue.KEEP_ALIVE}).encode()
        code, output = run_bounded(module_command("local_ai_harness.providers.transports", str(self.ollama.port),
                                                  "gemma4:12b", "generate"),
                                   payload, 30, 65536, env={**os.environ, "HARNESS_GPU_WAIT_SECONDS": "0.3"})
        reply = json.loads(output)
        self.assertEqual((code, reply["failure"]), ("0", "gpu_queue_timeout"))
        self.assertGreaterEqual(reply["gpu_queue"]["wait_ms"], 250)
        self.assertEqual(self.ollama.calls, [])

    def test_the_worker_holds_the_slot_while_its_request_runs(self):
        from local_ai_harness.dispatch.task_runner import generate
        self.ollama.tags = [{"name": "gemma4:12b", "digest": gpu_queue_digest("gemma4:12b")}]
        seen = {}

        def slow(path, body):
            seen.update(gpu_queue.status())
            return self.generation(path, body)

        self.ollama.reply = slow
        content, failure, _ = generate(self.ollama.port, "gemma4:12b", "generate", {"prompt": "hi"}, 16, 512)
        self.assertEqual((content, failure), ("hello", None))
        self.assertTrue(seen["locked"])
        self.assertNotEqual(seen["holder"]["pid"], os.getpid())

    def test_log_review_does_not_fall_back_to_another_model_after_a_queue_timeout(self):
        from local_ai_harness import log_analysis
        self.ollama.tags = [{"name": "qwen3.5:4b", "digest": gpu_queue_digest("qwen3.5:4b")}]
        self.hold("gemma4:12b")
        log = "req=a event=request_start\nreq=a event=request_end outcome=ok\n"
        with patch.dict(os.environ, {"HARNESS_GPU_WAIT_SECONDS": "0.2"}), \
                patch.object(log_analysis, "ask_free") as free:
            report = log_analysis.assess(log, "a", model="qwen3.5:4b", ollama_port=self.ollama.port,
                                         verify_with_model=True, free_config={"provider": "opencode"})
        free.assert_not_called()
        self.assertEqual(report["stages"]["ollama"]["reason"], "gpu_queue_timeout")
        self.assertEqual(report["stages"]["free"]["reason"], "gpu_unavailable")
        self.assertTrue(report["needs_review"])

    def test_the_worker_refuses_a_request_without_the_short_keep_alive(self):
        from local_ai_harness.paths import module_command
        from local_ai_harness.providers.transports import run_bounded
        self.ollama.tags = [{"name": "gemma4:12b", "digest": gpu_queue_digest("gemma4:12b")}]
        payload = json.dumps({"model": "gemma4:12b", "prompt": "x", "keep_alive": -1}).encode()
        code, output = run_bounded(module_command("local_ai_harness.providers.transports", str(self.ollama.port),
                                                  "gemma4:12b", "generate"), payload, 30, 4096)
        self.assertEqual((code, json.loads(output)), ("0", {"failure": "placement_mismatch"}))
        self.assertEqual(self.ollama.calls, [])

    def test_dispatch_holds_a_job_for_a_person_when_the_gpu_is_busy(self):
        from local_ai_harness.api import dispatch
        from local_ai_harness.dispatch import runner
        self.ollama.tags = [{"name": model, "digest": gpu_queue_digest(model)}
                            for model in ("gemma4:latest", "gemma4:26b-a4b-it-qat")]
        self.ollama.reply = self.generation
        self.hold("bonsai-2:27b")
        with TemporaryDirectory() as directory:
            source = Path(directory) / "notice.txt"
            source.write_text("Maintenance notice.", encoding="utf-8")
            job = Path(directory) / "job.json"
            with patch.dict(os.environ, {"HARNESS_GPU_WAIT_SECONDS": "0.2"}), \
                    patch.object(runner, "OLLAMA_PORT", self.ollama.port), \
                    patch.object(runner, "invoke", return_value=("1", {}, 0)):
                result = dispatch(job=job, task="translate", input=source, source_language="English",
                                  target_language="Korean")
        self.assertEqual(result.exit_code, 2)
        self.assertEqual((result.payload["status"], result.payload["reason"]), ("awaiting_approval", "gpu_unavailable"))
        self.assertEqual(result.payload["workers"], [])
        self.assertEqual(result.payload["worker_history"][0]["failure"], "gpu_queue_timeout")
        self.assertEqual(result.payload["reviews"], [])
        self.assertEqual(self.ollama.calls, [])

    def test_adapters_receive_an_invalid_queue_folder_unchanged_so_a_gpu_call_reports_it(self):
        from local_ai_harness.providers.transports import adapter_env
        with patch.dict(os.environ, {"HARNESS_GPU_QUEUE": "relative/gpu"}):
            self.assertEqual(adapter_env()["HARNESS_GPU_QUEUE"], "relative/gpu")

    def test_a_late_wake_up_after_the_limit_does_not_take_the_slot(self):
        _, release = self.hold()
        clock = iter([0.0, 0.0, 0.5])  # start, check before sleeping, late wake-up
        with patch.object(gpu_queue, "monotonic", lambda: next(clock, 0.5)), \
                patch.object(gpu_queue, "sleep", lambda seconds: release()), \
                patch.object(gpu_queue, "POLL_SECONDS", 0.1):
            with self.assertRaises(gpu_queue.GpuQueueTimeout):
                with gpu_queue.slot("gemma4:12b", self.ollama.port, role="test", wait=0.3):
                    self.fail("took the slot after the limit")

    def test_the_worker_refuses_a_cpu_model_request_without_cpu_placement(self):
        from local_ai_harness.paths import module_command
        from local_ai_harness.providers.transports import run_bounded
        self.ollama.tags = [{"name": "gemma3:1b", "digest": gpu_queue_digest("gemma3:1b")}]
        payload = json.dumps({"model": "gemma3:1b", "prompt": "x", "options": {},
                              "keep_alive": gpu_queue.KEEP_ALIVE}).encode()
        code, output = run_bounded(module_command("local_ai_harness.providers.transports", str(self.ollama.port),
                                                  "gemma3:1b"), payload, 30, 4096)
        self.assertEqual((code, json.loads(output)), ("0", {"failure": "placement_mismatch"}))
        self.assertEqual(self.ollama.calls, [])

    def test_the_local_opencode_reviewer_waits_for_the_gpu_within_its_deadline(self):
        from contextlib import chdir
        from time import monotonic
        from local_ai_harness.providers import review_opencode
        self.hold("qwen3.5:4b")
        tag = {"name": review_opencode.LOCAL_MODEL, "digest": review_opencode.LOCAL_DIGEST}
        with TemporaryDirectory() as directory, chdir(directory), \
                patch.dict(os.environ, {"HARNESS_ADAPTER_DEADLINE": str(monotonic() + 1.5)}), \
                patch.object(review_opencode, "local_json", return_value={"models": [tag]}), \
                patch.object(review_opencode, "run_bounded", return_value=("0", b"")) as backend:
            outcome = review_opencode.review("unused", {}, False)
        self.assertEqual(outcome["reason"], "gpu_queue_timeout")
        backend.assert_not_called()

    def test_the_local_opencode_reviewer_shortens_keep_alive_after_its_run(self):
        from contextlib import chdir
        from local_ai_harness.providers import review_opencode
        tag = {"name": review_opencode.LOCAL_MODEL, "digest": review_opencode.LOCAL_DIGEST, "size_vram": 0}
        reply = json.dumps({"type": "text", "part": {"text": '{"outcome":"approved"}'}}).encode()
        with TemporaryDirectory() as directory, chdir(directory), \
                patch.object(review_opencode, "local_json", return_value={"models": [tag]}) as fetch, \
                patch.object(review_opencode, "run_bounded", return_value=("0", reply)):
            outcome = review_opencode.review("unused", {}, False)
        self.assertEqual(outcome["outcome"], "approved")
        posted = [json.loads(call.args[3]) for call in fetch.call_args_list if call.args[0] == "POST"]
        self.assertEqual(posted, [{"model": review_opencode.LOCAL_MODEL, "keep_alive": gpu_queue.KEEP_ALIVE}])

    def test_adapters_receive_the_queue_folder(self):
        from local_ai_harness.providers.transports import adapter_env
        self.assertEqual(adapter_env()["HARNESS_GPU_QUEUE"], str(self.queue))


def gpu_queue_digest(model):
    from local_ai_harness.providers.transports import MODELS, TASK_MODELS
    return {**MODELS, **TASK_MODELS}[model]


if __name__ == "__main__":
    unittest.main()
