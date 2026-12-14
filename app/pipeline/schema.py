"""
Pydantic schemas the LangGraph engine must produce. Any parse that doesn't
validate against this is rejected and retried / sent to fallback — this is
what "validated JSON schemas" means in practice, not just "the LLM returned
some JSON".
"""
from pydantic import BaseModel, Field
from typing import Literal, Optional


class GPSPoint(BaseModel):
    lat: float
    lon: float
    ts: float


class ParsedUtterance(BaseModel):
    transcript: str
    intent: Literal[
        "navigation", "status_update", "emergency", "small_talk", "unknown"
    ]
    entities: dict[str, str] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    location: Optional[GPSPoint] = None


class PipelineEvent(BaseModel):
    """What actually gets hashed and shipped to S3."""
    event_id: str
    parsed: ParsedUtterance
    source: Literal["llm", "cache", "on_device_fallback"]
    sha256: str
