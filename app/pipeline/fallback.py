"""
On-device fallback: guarantees the pipeline always produces a valid
ParsedUtterance even with no network, no API key, or a cloud timeout —
this is the "reliability" half of the brief, distinct from the semantic
cache (which is a speed optimization, not a safety net).
"""
from app.pipeline.schema import ParsedUtterance, GPSPoint
from typing import Optional


_KEYWORDS = {
    "emergency": ["help", "emergency", "sos", "danger", "hurt"],
    "navigation": ["turn", "route", "directions", "navigate", "left", "right"],
    "status_update": ["status", "battery", "eta", "how far"],
}


def on_device_parse(transcript: str, location: Optional[dict]) -> ParsedUtterance:
    text = transcript.lower()
    intent = "unknown"
    for candidate_intent, words in _KEYWORDS.items():
        if any(w in text for w in words):
            intent = candidate_intent
            break
    else:
        if text.strip():
            intent = "small_talk"

    return ParsedUtterance(
        transcript=transcript,
        intent=intent,  # type: ignore[arg-type]
        entities={},
        # Deliberately conservative: fallback path never claims high certainty
        confidence=0.4 if intent != "unknown" else 0.0,
        location=GPSPoint(**location) if location else None,
    )
