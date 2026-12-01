import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from local_ai_harness.providers import transports


class RequiredGateway(unittest.TestCase):
    def test_valid_prediction_records_worker_choice_and_fallback_distinctly(self):
        from local_ai_harness.providers import gateway
        for selected, confidence, policy in (("model", .9, "laya"), ("hold", .8, "evaluated_fallback")):
            with self.subTest(selected=selected), TemporaryDirectory() as tmp, \
                    patch.dict("os.environ", {"HARNESS_GATEWAY_TRACES": tmp}), \
                    patch("local_ai_harness.providers.gateway.run_bounded", return_value=("0", json.dumps({
                        "selected": selected, "confidence": confidence}).encode())) as predict:
                with gateway.call("model", "review", timeout=10):
                    pass
                events = [json.loads(s) for s in next(Path(tmp).glob("*.jsonl")).read_text().splitlines()]
                self.assertEqual([e["event"] for e in events], ["route_start", "adapter_start", "adapter_return"])
                self.assertEqual(events[0]["routing"], "laya")
                self.assertEqual(events[1]["policy"], policy)
                predict.assert_called_once()

    def test_trace_path_failure_is_reported_before_inference(self):
        from local_ai_harness.providers import gateway
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "occupied"
            path.touch()
            with patch.dict("os.environ", {"HARNESS_GATEWAY_TRACES": str(path)}), \
                    self.assertRaisesRegex(transports.UpstreamFailure, "gateway_trace_unavailable"):
                with gateway.call("model", "generate", policy="fixed_local"):
                    self.fail("called without recording route")

    def test_failed_trace_cannot_mask_backend_interrupt(self):
        from local_ai_harness.providers import gateway
        from io import BufferedWriter, RawIOBase, TextIOWrapper

        class FullDisk(RawIOBase):
            writes = 0

            def writable(self):
                return True

            def write(self, data):
                FullDisk.writes += 1
                if FullDisk.writes > 2:
                    raise OSError("full")
                return len(data)

        def open_trace(*args, **kwargs):
            return TextIOWrapper(BufferedWriter(FullDisk()), encoding="utf-8")
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"HARNESS_GATEWAY_TRACES": tmp}), \
                patch.object(Path, "open", side_effect=open_trace), \
                self.assertRaises(KeyboardInterrupt):
            with gateway.call("model", "review", policy="fixed_local"):
                raise KeyboardInterrupt

    def test_router_failure_prevents_backend_request(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"HARNESS_GATEWAY_TRACES": tmp}), \
                patch("local_ai_harness.providers.gateway.run_bounded", return_value=("1", b"")), \
                self.assertRaises(transports.UpstreamFailure):
            from local_ai_harness.providers import gateway
            with gateway.call("model", "generate", timeout=10):
                self.fail("backend called after unavailable router")
