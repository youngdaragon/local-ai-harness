"""Python generation criteria and syntax validation for dispatch."""
import re
from sys import version_info

from local_ai_harness.providers.transports import InputError


CRITERIA = "Return a complete Python 3.11 module that meets the specification. Return source only."
WORKERS = {
    "ornith-1.5:9b": "Passes both CSV generation and multi-step reconciliation tests.",
    "gemma4:26b-a4b-it-qat": "Passes both CSV generation and multi-step reconciliation tests.",
}
SOURCE_FENCE = re.compile(r"[ \t]*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```[ \t]*",
                          re.IGNORECASE | re.DOTALL)


def instructions(request):
    return request["text"]


def require_python_311():
    if version_info[:2] != (3, 11):
        raise InputError("python_3_11_required")


def normalize_source(content):
    """Unwrap a standalone Markdown fence and check syntax on Python 3.11."""
    require_python_311()
    source = content.rstrip("\r\n")
    fence = SOURCE_FENCE.fullmatch(source.lstrip("\r\n"))
    if fence:
        source = fence[1]
    if not source.strip():
        return None
    source += "\n"
    try:
        compile(source.encode("utf-8"), "<generated source>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return source
