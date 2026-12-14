"""
Semantic cache: if a new transcript is close enough (cosine similarity)
to something already parsed, reuse that result instead of re-running the
LangGraph/LLM call. This is what keeps repeated or near-duplicate
utterances ("turn left" said three times on a route) inside the
sub-400ms budget.

Kept as a small in-process store (list of vectors) — swap for FAISS or a
vector DB if the cache needs to outlive one process or grow past a few
thousand entries.
"""
import asyncio
import time
from dataclasses import dataclass, field

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings


@dataclass
class CacheEntry:
    transcript: str
    embedding: np.ndarray
    result: dict
    ts: float = field(default_factory=time.time)


class SemanticCache:
    def __init__(self):
        self._model = SentenceTransformer("all-MiniLM-L6-v2")
        self._entries: list[CacheEntry] = []
        self._lock = asyncio.Lock()

    def _embed(self, text: str) -> np.ndarray:
        vec = self._model.encode(text, normalize_embeddings=True)
        return vec

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))  # already normalized -> dot == cosine

    async def lookup(self, transcript: str) -> dict | None:
        if not transcript.strip():
            return None
        loop = asyncio.get_event_loop()
        query_vec = await loop.run_in_executor(None, self._embed, transcript)

        async with self._lock:
            best_score, best_entry = 0.0, None
            for entry in self._entries:
                score = self._cosine(query_vec, entry.embedding)
                if score > best_score:
                    best_score, best_entry = score, entry

        if best_entry and best_score >= settings.CACHE_SIMILARITY_THRESHOLD:
            return best_entry.result
        return None

    async def store(self, transcript: str, result: dict):
        if not transcript.strip():
            return
        loop = asyncio.get_event_loop()
        vec = await loop.run_in_executor(None, self._embed, transcript)

        async with self._lock:
            self._entries.append(CacheEntry(transcript, vec, result))
            if len(self._entries) > settings.CACHE_MAX_ENTRIES:
                # evict oldest — simple FIFO, fine for a demo-scale cache
                self._entries.pop(0)
