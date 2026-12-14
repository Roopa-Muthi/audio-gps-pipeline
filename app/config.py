"""
Central configuration for the pipeline.
Reads from environment variables (.env) so secrets never live in code.
"""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # --- Latency budget ---
    MAX_LATENCY_MS: int = 400          # end-to-end budget per pipeline tick
    AUDIO_CHUNK_MS: int = 250          # how much audio we buffer before transcribing
    GPS_POLL_HZ: float = 2.0           # simulated GPS updates per second

    # --- Whisper (local) ---
    WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL_SIZE", "small")
    WHISPER_DEVICE: str = os.getenv("WHISPER_DEVICE", "cpu")       # "cuda" if you have a GPU
    WHISPER_COMPUTE_TYPE: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

    # --- Semantic cache ---
    CACHE_SIMILARITY_THRESHOLD: float = 0.86
    CACHE_MAX_ENTRIES: int = 500

    # --- AWS S3 ---
    S3_BUCKET: str = os.getenv("S3_BUCKET", "")
    S3_REGION: str = os.getenv("AWS_REGION", "ap-south-1")
    S3_PREFIX: str = os.getenv("S3_PREFIX", "pipeline-events/")

    # --- Fallback ---
    MAX_CLOUD_RETRIES: int = 2
    FALLBACK_ON_TIMEOUT_MS: int = 1500  # if nothing responds within this, use on-device fallback


settings = Settings()
