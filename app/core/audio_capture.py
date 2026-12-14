"""
Real microphone capture.

sounddevice runs its callback on a dedicated PortAudio thread (not asyncio),
so we bridge it into the asyncio world with loop.call_soon_threadsafe.
This is the "multi-threaded" half of the pipeline: audio I/O never blocks
the event loop that runs GPS + LangGraph parsing.
"""
import asyncio
import queue
import threading
import numpy as np
import sounddevice as sd

from app.config import settings

SAMPLE_RATE = 16000  # Whisper expects 16kHz mono


class AudioCapture:
    def __init__(self, chunk_ms: int = settings.AUDIO_CHUNK_MS):
        self.chunk_ms = chunk_ms
        self.chunk_samples = int(SAMPLE_RATE * chunk_ms / 1000)
        self._raw_queue: "queue.Queue[np.ndarray]" = queue.Queue()
        self._stream: sd.InputStream | None = None
        self._stop_event = threading.Event()

    def _callback(self, indata, frames, time_info, status):
        # Runs on PortAudio's own thread — keep it fast, no I/O, no async here.
        if status:
            # xruns / overflows land here; don't raise, just note and continue
            pass
        self._raw_queue.put(indata.copy())

    def start(self):
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.chunk_samples,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        self._stop_event.set()
        if self._stream:
            self._stream.stop()
            self._stream.close()

    async def stream(self):
        """
        Async generator that yields raw float32 mono chunks.
        Bridges the thread-fed queue.Queue into an async-friendly poll
        without blocking the event loop (uses a short sleep + non-blocking get).
        """
        loop = asyncio.get_event_loop()
        while not self._stop_event.is_set():
            try:
                chunk = await loop.run_in_executor(None, self._raw_queue.get, True, 1.0)
                yield chunk.flatten()
            except queue.Empty:
                continue
