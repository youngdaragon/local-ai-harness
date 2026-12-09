"""Let tests drive reviewer reply handling with fake adapters."""
from unittest.mock import patch

from local_ai_harness import log_analysis


def run_fake_reviewers(case):
    """Run each configured argv as given for the rest of a test case.

    Production runs only the bundled OpenCode adapter; tests of reply handling replace it
    with small scripts, so they skip that check explicitly here.
    """
    patcher = patch.object(log_analysis, "bounded_reviewer_command", lambda config: config["argv"])
    patcher.start()
    case.addCleanup(patcher.stop)
