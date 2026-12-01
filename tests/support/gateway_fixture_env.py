"""Point test subprocesses at the synthetic Laya module and isolated traces."""
import os
import tempfile
import unittest
from unittest.mock import patch

from tests.support import SUPPORT


GATEWAY_FIXTURE = SUPPORT / "gateway_fixture"


def setUpModule():
    trace = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(trace.cleanup)
    env = patch.dict(os.environ, {"HARNESS_LAYA_ROOT": str(GATEWAY_FIXTURE),
                                  "HARNESS_GATEWAY_TRACES": trace.name})
    env.start()
    unittest.addModuleCleanup(env.stop)
