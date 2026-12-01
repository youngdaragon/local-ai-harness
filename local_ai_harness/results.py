"""Structured results for the CLI and Python interfaces."""
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class RunResult:
    """A run's process exit code and JSON-compatible payload."""

    exit_code: int
    payload: dict

    @property
    def status(self) -> Literal["ok", "hold", "error"]:
        if self.exit_code == 0:
            return "ok"
        return "hold" if self.exit_code == 2 else "error"
