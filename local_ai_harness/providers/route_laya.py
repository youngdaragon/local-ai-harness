"""Call the project-isolated Laya decision API."""
from contextlib import redirect_stdout
from functools import lru_cache
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import wave
import zlib

from local_ai_harness.paths import ROOT


@lru_cache(maxsize=1)
def router(preload=False):
    root = Path(os.environ.get("HARNESS_LAYA_ROOT", ROOT / ".runs"))
    os.environ["HF_HOME"] = str(root / "laya-cache")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "0" if preload else "1"
    sys.path.insert(0, str(root / "laya"))
    from laya import Router
    return Router(device="cpu")


def predict(packet):
    options = {**packet["candidates"], "hold": "Choose this when the evidence does not support a worker choice."}
    state = {k: v for k, v in packet.items() if k != "candidates"}
    response = router().predict(state, {"worker": {
        "type": "choice", "instructions": "Select the best evaluated worker to meet the criteria and address any revision.",
        "criteria": options}}, model="english")
    answer = response["answers"]["worker"]
    return {"selected": answer.get("choice"), "confidence": answer.get("answer_confidence")}


def predict_media(packet):
    """Ask Laya's vega lane one choice question about an image or a recording, and keep its answer.

    No threshold is applied here: Laya does not calibrate an image answer, so the 0.65 worker
    threshold does not carry over, and `calibrated` reports what Laya said about it.
    """
    kind = packet["media"]
    if kind not in ("image", "audio"):
        raise ValueError("media must be image or audio")
    question = {"type": "choice", "instructions": packet["question"], "criteria": packet["options"]}
    response = router().predict(None, {"answer": question}, **{kind: packet["path"]})
    answer = response["answers"]["answer"]
    result = {
        "media": kind, "choice": answer.get("choice"), "answer_confidence": answer.get("answer_confidence"),
        "calibrated": answer.get("calibrated", response.get("calibrated")),
        **{key: answer[key] for key in ("route", "route_reason", "prediction_set", "abstain") if key in answer},
        "model": (response.get("routing") or {}).get("model"), "modality": response.get("modality"),
    }
    if "transcript" in response:
        result["transcript"] = response["transcript"]
    return result


def resolve_worker(candidates, code, answer, ms):
    selected = answer.get("selected")
    confidence = answer.get("confidence")
    if (code == "0" and isinstance(selected, str) and selected in candidates
            and type(confidence) in (int, float) and 0.65 <= confidence <= 1):
        return selected, {"reason": "laya", "elapsed_ms": ms, "details": answer}
    return next(iter(candidates)), {
        "reason": "evaluated_fallback", "elapsed_ms": ms,
        "failure": answer.get("failure", (
            "below_confidence" if isinstance(selected, str) and selected in candidates
            else "no_choice" if code == "0" else code
        )),
        "details": {key: answer[key] for key in ("selected", "confidence") if key in answer},
    }


def preload_media():
    """Download the vega reader and the vision and speech models it loads only on first use."""
    laya = router(True).preload(["vega"])
    question = {"answer": {"type": "choice", "instructions": "Is anything shown or said?",
                           "criteria": {"yes": "something is shown or said", "no": "nothing"}}}
    with TemporaryDirectory() as directory:
        image, audio = Path(directory) / "blank.png", Path(directory) / "silence.wav"
        rows = b"".join(b"\0" + b"\xff" * 96 for _ in range(32))
        image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"".join(
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
            for kind, data in ((b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0)),
                               (b"IDAT", zlib.compress(rows)), (b"IEND", b""))))
        with wave.open(str(audio), "wb") as sound:
            sound.setnchannels(1)
            sound.setsampwidth(2)
            sound.setframerate(16000)
            sound.writeframes(b"\0\0" * 16000)
        laya.predict(None, question, image=str(image))
        laya.predict(None, question, audio=str(audio))


def main():
    try:
        if sys.argv[1:] == ["--preload"]:
            router(True).preload(["english"])
            print(json.dumps({"checkpoint": "convaiinnovations/laya"}))
        elif sys.argv[1:] == ["--preload-media"]:
            with redirect_stdout(sys.stderr):  # vegaml prints notices; stdout carries only the reply
                preload_media()
            print(json.dumps({"checkpoint": "nandakishorm/vega-U", "speech": "distil-whisper/distil-small.en"}))
        elif sys.argv[1:] == ["--media"]:
            with redirect_stdout(sys.stderr):
                answer = predict_media(json.load(sys.stdin))
            print(json.dumps(answer))
        else:
            print(json.dumps(predict(json.load(sys.stdin))))
    except Exception as error:
        print(json.dumps({"failure": type(error).__name__, "detail": str(error)[:300]}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
