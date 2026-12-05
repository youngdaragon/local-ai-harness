"""Evaluate source-bound claims against the Sora Art Market samples."""
from hashlib import sha256
import re


def evaluate_source_evidence(notice, poster_image, fixture):
    poster_digest = sha256(poster_image).hexdigest()
    # The transcription applies to the checked-in poster image.
    poster = fixture["poster_transcript"] if poster_digest == fixture["poster_sha256"] else ""
    source_lines = {"notice.txt": notice.splitlines(), "poster.png": poster.splitlines()}

    entries = []
    for case in fixture["cases"]:
        expected = fixture["answers"][case["question"]]
        numbers = re.findall(r"\d[\d,]*", expected["quote"])
        value_quoted = str(expected["value"]) in {number.replace(",", "") for number in numbers}
        source_verified = value_quoted and expected["quote"] in source_lines.get(expected["source"], ())
        accepted = source_verified and case["candidate"] == expected
        entries.append({
            "id": case["id"],
            "expected": expected,
            "candidate": case["candidate"],
            "source_verified": source_verified,
            "accepted": accepted,
            "passed": source_verified and accepted == case["accept"],
        })
    return {"passed": sum(entry["passed"] for entry in entries), "total": len(entries), "cases": entries}
