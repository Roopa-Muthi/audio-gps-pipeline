import asyncio
import pytest

from app.pipeline.fallback import on_device_parse
from app.pipeline.schema import ParsedUtterance
from app.security.integrity import sha256_of, verify
from app.pipeline.langgraph_engine import parse_conversation


def test_on_device_fallback_emergency():
    result = on_device_parse("help I need help", {"lat": 1.0, "lon": 2.0, "ts": 0.0})
    assert isinstance(result, ParsedUtterance)
    assert result.intent == "emergency"


def test_on_device_fallback_empty():
    result = on_device_parse("", None)
    assert result.intent == "unknown"
    assert result.confidence == 0.0


def test_sha256_deterministic_and_order_independent():
    a = {"b": 2, "a": 1}
    b = {"a": 1, "b": 2}
    assert sha256_of(a) == sha256_of(b)
    assert verify(a, sha256_of(b))


@pytest.mark.asyncio
async def test_langgraph_offline_heuristic_navigation():
    # No OPENAI_API_KEY set in test env -> exercises the offline heuristic path
    result = await parse_conversation("please turn left at the light", None)
    assert result["intent"] == "navigation"
    assert 0.0 <= result["confidence"] <= 1.0
