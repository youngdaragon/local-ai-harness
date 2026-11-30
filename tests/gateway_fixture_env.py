"""Point test subprocesses at the synthetic Laya module and isolated traces."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch



def setUpModule():
    trace = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(trace.cleanup)
    env = patch.dict(os.environ, {"HARNESS_LAYA_ROOT": str(Path(__file__).with_name("gateway_fixture")),
                                  "HARNESS_GATEWAY_TRACES": trace.name})
    env.start()
    unittest.addModuleCleanup(env.stop)
