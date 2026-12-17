"""Ask Laya a choice question about one image or recording, in a bounded child process."""
import json
from pathlib import Path
from time import monotonic

from local_ai_harness.paths import module_command
from local_ai_harness.providers.transports import run_bounded
from local_ai_harness.results import RunResult

# A cold CPU load of the vega reader, and of its speech model for a recording, takes most of this.
MEDIA_TIMEOUT = 300


def judge_media(*, question, options, image=None, audio=None):
    """Return Laya's choice, confidence, calibration flag and, for speech, its transcript."""
    if (image is None) == (audio is None):
        return RunResult(1, {"error": "media_required"})
    kind, path = ("image", image) if image is not None else ("audio", audio)
    try:
        readable = Path(path).is_file()
    except (OSError, ValueError):
        readable = False
    if not readable:
        return RunResult(1, {"error": "unreadable_input", "media": kind})
    if not isinstance(question, str) or not question.strip():
        return RunResult(1, {"error": "question_required"})
    if (not isinstance(options, dict) or len(options) < 2
            or not all(isinstance(key, str) and key.strip() and isinstance(value, str)
                       for key, value in options.items())):
        return RunResult(1, {"error": "options_invalid"})
    packet = {"media": kind, "path": str(Path(path).resolve()), "question": question, "options": options}
    started = monotonic()
    code, output = run_bounded(module_command("local_ai_harness.providers.route_laya", "--media"),
                               json.dumps(packet).encode(), MEDIA_TIMEOUT, 65536)
    elapsed_ms = round((monotonic() - started) * 1000)
    try:
        value = json.loads(output)
    except ValueError:
        value = None
    if code == "0" and isinstance(value, dict) and "failure" not in value:
        return RunResult(0, {"result": value, "model_calls": 1, "elapsed_ms": elapsed_ms})
    failure = {"error": "laya_timeout" if code == "timeout" else "laya_unavailable", "elapsed_ms": elapsed_ms}
    if isinstance(value, dict):
        failure.update({key: value[key] for key in ("failure", "detail") if key in value})
    return RunResult(1, failure)
