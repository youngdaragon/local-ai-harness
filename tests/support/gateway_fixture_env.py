"""Point test subprocesses at the synthetic Laya module, isolated traces and an isolated GPU queue."""
import os
import tempfile
import unittest
from unittest.mock import patch

from tests.support import SUPPORT


GATEWAY_FIXTURE = SUPPORT / "gateway_fixture"


def setUpModule():
    trace = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(trace.cleanup)
    queue = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(queue.cleanup)
    env = patch.dict(os.environ, {"HARNESS_LAYA_ROOT": str(GATEWAY_FIXTURE),
                                  "HARNESS_GATEWAY_TRACES": trace.name,
                                  "HARNESS_GPU_QUEUE": queue.name})
    env.start()
    unittest.addModuleCleanup(env.stop)
