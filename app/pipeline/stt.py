"""
Local speech-to-text using faster-whisper.

Guards against Whisper hallucinations on silence/noise:
  1. RMS energy gate skips windows that are effectively silent.
  2. Decoding is capped (max_new_tokens) and n-gram repeats are blocked, so a
     repetition loop can't stall the pipeline for seconds.
  3. Low-confidence segments are dropped.
  4. Known phantom phrases ("thank you", "bye"...) are dropped when the audio
     was quiet, and repetitive output is dropped always.
"""
import asyncio
import os
import re

import numpy as np
from faster_whisper import WhisperModel

from app.config import settings

MIN_RMS = float(os.getenv("WHISPER_MIN_RMS", "0.01"))     # below: silence, skip entirely
QUIET_RMS = float(os.getenv("WHISPER_QUIET_RMS", "0.03"))  # below: distrust phantom phrases
MAX_NO_SPEECH_PROB = 0.6
MIN_AVG_LOGPROB = -1.0

_PHANTOM_PHRASES = {
    "thank you", "thanks", "thanks for watching", "thank you for watching",
    "bye", "bye bye", "you",
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", "", text.lower())).strip()


def _looks_repetitive(text: str) -> bool:
    words = _normalize(text).split()
    return len(words) >= 6 and len(set(words)) / len(words) < 0.5


class Transcriber:
    def __init__(self):
        self._model = WhisperModel(
            settings.WHISPER_MODEL_SIZE,
            device=settings.WHISPER_DEVICE,
            compute_type=settings.WHISPER_COMPUTE_TYPE,
        )

    def _transcribe_sync(self, audio_chunk: np.ndarray) -> str:
        rms = float(np.sqrt(np.mean(np.square(audio_chunk))))
        if rms < MIN_RMS:
            return ""

        segments, _info = self._model.transcribe(
            audio_chunk,
            language="en",
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            max_new_tokens=48,        # a 1s window never needs more
            no_repeat_ngram_size=3,   # blocks "Bye. Bye. Bye." loops
        )

        kept = []
        for seg in segments:
            if seg.no_speech_prob > MAX_NO_SPEECH_PROB and seg.avg_logprob < MIN_AVG_LOGPROB:
                continue
            text = seg.text.strip()
            if text:
                kept.append(text)

        result = " ".join(kept).strip()
        if not result or _looks_repetitive(result):
            return ""
        if rms < QUIET_RMS and _normalize(result) in _PHANTOM_PHRASES:
            return ""
        return result

    async def transcribe(self, audio_chunk: np.ndarray) -> str:
        """Runs the blocking model call in a worker thread so it never
        stalls the asyncio event loop that GPS/LangGraph share."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._transcribe_sync, audio_chunk)