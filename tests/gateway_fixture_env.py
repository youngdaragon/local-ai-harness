"""Install the router double only around tests of synthetic downstream services."""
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
    # The subprocess loads the fixture itself. Keep the parent interpreter isolated.
    router = patch("route_laya.predict", side_effect=lambda p: {
        "selected": next(iter(p["candidates"])), "confidence": 0.95})
    router.start()
    unittest.addModuleCleanup(router.stop)
