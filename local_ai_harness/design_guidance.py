"""Select the harness UI guidance for explicit requests."""
import re
from pathlib import Path

from local_ai_harness.paths import ROOT
from local_ai_harness.results import RunResult


_DESIGN_FILE = r"(?<![\w.-])design\.md(?![a-z0-9_-]|\.[a-z0-9_-])"
_EXPLICIT_REQUEST = re.compile(
    rf"""
    \b(?<!not\ )(?<!not\ ever\ )(?<!don't\ )(?<!never\ )
    (?:
        (?:apply|follow|read|use)\ (?:the\ |our\ )?[`"']?(?:\./)?{_DESIGN_FILE}
        | (?:apply|define|follow|give|need|provide|recommend|request|set|suggest|use|want|write)[ ]
          (?:me\ |some\ |the\ )*(?:front[ -]?end|ui)\ design\ (?:guidance|guidelines)\b
    )
    | {_DESIGN_FILE}`?(?:(?:을|를)?\s*적용(?:해|하여|하라|하세요|하고)(?!(?:선|서는|서도|도)\s*안)|에\s*(?:따라|맞춰))
    | (?:프론트\s*엔드|ui)\s*디자인\s*지침(?:(?:을|이)?\s*
      (?:정해|정리해|제공|제안|작성|적용해|만들|알려|필요(?!\s*없)|부탁|줘)
      | 에\s*(?:따라|맞춰))
    """,
    re.VERBOSE,
)


def select_design_guidance(prompt: str) -> Path | None:
    """Return the checkout's guide if the prompt explicitly requests it."""
    normalized = " ".join(prompt.casefold().replace("’", "'").split())
    if _EXPLICIT_REQUEST.search(normalized):
        return ROOT / "DESIGN.md"
    return None


def design_guidance(prompt: str, *, dry_run: bool = False) -> RunResult:
    """Report the selection and load the guide during normal execution."""
    path = select_design_guidance(prompt)
    payload = {"design_path": str(path) if path is not None else None, "model_calls": 0}
    if path is not None and not dry_run:
        payload["content"] = path.read_text(encoding="utf-8")
    return RunResult(0, payload)
