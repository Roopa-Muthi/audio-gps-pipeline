"""
Ties everything together.

Concurrency model:
  - Audio capture runs on PortAudio's own OS thread (audio_capture.py),
    bridged into asyncio.
  - GPS simulation is a plain asyncio task.
  - Whisper transcription and embedding calls are CPU-bound, so they run
    in the default thread pool executor.
  - Per-utterance processing (cache, LangGraph, hashing, S3 hand-off) runs
    as separate asyncio tasks so audio and GPS keep flowing meanwhile.

Latency:
  - parse_ms:      cache lookup + LangGraph (or fallback) + hashing
  - end_to_end_ms: from the moment the audio window was complete until the
                   validated JSON is ready (includes Whisper transcription)
  Per-source stats (cache / llm / on_device_fallback) are printed on exit.
"""
import asyncio
import logging
import time
import uuid
from collections import defaultdict

import numpy as np

from app.config import settings
from app.core.audio_capture import AudioCapture
from app.core.gps_stream import GPSStream
from app.core.s3_uploader import S3Uploader
from app.pipeline.fallback import on_device_parse
from app.pipeline.langgraph_engine import parse_conversation
from app.pipeline.semantic_cache import SemanticCache
from app.pipeline.stt import Transcriber
from app.security.integrity import sha256_of

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("orchestrator")

# Number of 250ms chunks per transcription window (4 -> ~1s of audio)
WINDOW_CHUNKS = 4


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
    return ordered[idx]


class PipelineOrchestrator:
    def __init__(self):
        self.audio = AudioCapture()
        self.gps = GPSStream()
        self.transcriber = Transcriber()
        self.cache = SemanticCache()
        self.uploader = S3Uploader()

        self._latest_gps: dict | None = None
        self._tasks: set[asyncio.Task] = set()   # keep refs so tasks aren't GC'd
        self._e2e_latencies: list[float] = []
        self._parse_latencies: list[float] = []
        self._by_source: dict[str, list[float]] = defaultdict(list)  # parse_ms per source

    # ---------- helpers ----------

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._on_task_done)
        return task

    def _on_task_done(self, task: asyncio.Task):
        self._tasks.discard(task)
        if not task.cancelled() and task.exception():
            logger.error("Background task failed: %s", task.exception())

    # ---------- GPS ----------

    async def _gps_updater(self):
        async for point in self.gps.stream():
            self._latest_gps = point

    # ---------- per-utterance processing ----------

    async def _process_utterance(self, transcript: str, window_ready_at: float):
        parse_start = time.perf_counter()
        location = self._latest_gps

        parsed: dict
        source: str

        cached = await self.cache.lookup(transcript)
        if cached is not None:
            parsed, source = cached, "cache"
        else:
            try:
                parsed, source = await asyncio.wait_for(
                    parse_conversation(transcript, location),
                    timeout=settings.FALLBACK_ON_TIMEOUT_MS / 1000,
                )
            except asyncio.TimeoutError:
                parsed = on_device_parse(transcript, location).model_dump()
                source = "on_device_fallback"

            # Only cache real LLM results, never fallback guesses.
            if source == "llm":
                await self.cache.store(transcript, parsed)

        event_id = str(uuid.uuid4())
        event = {
            "event_id": event_id,
            "parsed": parsed,
            "source": source,
            "sha256": sha256_of({"event_id": event_id, "parsed": parsed}),
        }

        now = time.perf_counter()
        parse_ms = (now - parse_start) * 1000
        e2e_ms = (now - window_ready_at) * 1000
        self._parse_latencies.append(parse_ms)
        self._e2e_latencies.append(e2e_ms)
        self._by_source[source].append(parse_ms)

        # Upload in the background so it never adds to measured latency
        self._spawn(self.uploader.upload_event(event))

        log = logger.info if e2e_ms <= settings.MAX_LATENCY_MS else logger.warning
        log(
            "[%s] '%s' -> %s (%s) parse=%.0fms end_to_end=%.0fms",
            event_id[:8], transcript, parsed["intent"], source, parse_ms, e2e_ms,
        )

    # ---------- audio ----------

    async def _audio_pipeline(self):
        buffer: list[np.ndarray] = []
        async for chunk in self.audio.stream():
            buffer.append(chunk)
            if len(buffer) < WINDOW_CHUNKS:
                continue

            audio_window = np.concatenate(buffer)
            buffer.clear()
            window_ready_at = time.perf_counter()

            transcript = await self.transcriber.transcribe(audio_window)
            if transcript:
                self._spawn(self._process_utterance(transcript, window_ready_at))

    # ---------- lifecycle ----------

    def _print_latency_summary(self):
        if not self._e2e_latencies:
            logger.info("No utterances processed, no latency stats.")
            return
        n = len(self._e2e_latencies)
        logger.info(
            "Latency over %d utterances | end_to_end p50=%.0fms p95=%.0fms | "
            "parse p50=%.0fms p95=%.0fms",
            n,
            _percentile(self._e2e_latencies, 50),
            _percentile(self._e2e_latencies, 95),
            _percentile(self._parse_latencies, 50),
            _percentile(self._parse_latencies, 95),
        )
        for source, values in sorted(self._by_source.items()):
            logger.info(
                "  %-18s n=%d parse p50=%.0fms p95=%.0fms",
                source, len(values), _percentile(values, 50), _percentile(values, 95),
            )

    async def run(self):
        self.audio.start()
        logger.info("Pipeline started. Speak into the microphone (Ctrl+C to stop).")
        try:
            await asyncio.gather(
                self._gps_updater(),
                self._audio_pipeline(),
            )
        finally:
            self.audio.stop()
            self.gps.stop()
            # Let in-flight uploads finish before exiting
            if self._tasks:
                await asyncio.gather(*self._tasks, return_exceptions=True)
            self._print_latency_summary()