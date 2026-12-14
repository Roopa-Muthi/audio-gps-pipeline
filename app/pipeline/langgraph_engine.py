"""
LangGraph state machine that turns a raw transcript + GPS point into a
validated ParsedUtterance, and reports where the result came from.

Graph shape:

    parse --> validate --(ok)--> END
                  |
                (fail, retries left) --> parse
                  |
                (fail, no retries) --> fallback --> END

LLM provider is configured through environment variables (any
OpenAI-compatible API works: OpenAI, Groq, Ollama, ...):

    LLM_API_KEY   (falls back to OPENAI_API_KEY)
    LLM_BASE_URL  (optional; e.g. https://api.groq.com/openai/v1)
    LLM_MODEL     (default: gpt-4o-mini)

With no key set, a keyword heuristic stands in for the LLM so the graph
still runs offline.
"""
import json
import os
from typing import Optional, TypedDict

from langgraph.graph import StateGraph, END
from pydantic import ValidationError

from app.config import settings
from app.pipeline.schema import ParsedUtterance
from app.pipeline.fallback import on_device_parse

_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
USE_REAL_LLM = bool(_API_KEY)

if USE_REAL_LLM:
    from langchain_openai import ChatOpenAI

    # max_retries=0: the graph owns retry policy. If the client also retried,
    # backoff delays would stack and blow the latency budget.
    _reasoning = os.getenv("LLM_REASONING_EFFORT")
    _extra = {"extra_body": {"reasoning_effort": _reasoning}} if _reasoning else {}

    _llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        api_key=_API_KEY,
        base_url=os.getenv("LLM_BASE_URL") or None,
        temperature=0,
        max_retries=0,
        timeout=float(os.getenv("LLM_TIMEOUT_S", "2")),
        model_kwargs=_extra,
    )

SYSTEM_PROMPT = (
    "You convert a spoken transcript into strict JSON with exactly these keys: "
    "intent (one of: navigation, status_update, emergency, small_talk, unknown), "
    "entities (object whose values are short strings), "
    "confidence (float between 0 and 1). "
    "Return JSON only, no prose, no markdown fences."
)

# Only these keys from the model output reach the schema. This stops stray or
# colliding keys (e.g. "transcript") from breaking validation.
_ALLOWED_KEYS = {"intent", "entities", "confidence"}


class GraphState(TypedDict):
    transcript: str
    location: Optional[dict]
    attempts: int
    parsed: Optional[dict]
    error: Optional[str]
    source: Optional[str]


def _strip_fences(text: str) -> str:
    """Models sometimes wrap JSON in ```json ... ``` despite instructions."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def _heuristic_parse(transcript: str) -> dict:
    """Offline stand-in for the LLM call (used when no API key is set)."""
    text = transcript.lower()
    if any(w in text for w in ("help", "emergency", "sos", "danger")):
        intent, confidence = "emergency", 0.9
    elif any(w in text for w in ("turn", "route", "directions", "navigate")):
        intent, confidence = "navigation", 0.75
    elif any(w in text for w in ("status", "battery", "eta")):
        intent, confidence = "status_update", 0.7
    elif text.strip() == "":
        intent, confidence = "unknown", 0.0
    else:
        intent, confidence = "small_talk", 0.5
    return {"intent": intent, "entities": {}, "confidence": confidence}


def _call_llm(transcript: str) -> dict:
    if not USE_REAL_LLM:
        return _heuristic_parse(transcript)

    resp = _llm.invoke([("system", SYSTEM_PROMPT), ("human", transcript)])
    raw = json.loads(_strip_fences(resp.content))

    cleaned = {k: v for k, v in raw.items() if k in _ALLOWED_KEYS}
    # Entity values must be strings for the schema
    cleaned["entities"] = {
        str(k): str(v) for k, v in (cleaned.get("entities") or {}).items()
    }
    return cleaned


def parse_node(state: GraphState) -> GraphState:
    try:
        raw = _call_llm(state["transcript"])
        return {**state, "parsed": raw, "error": None, "source": "llm"}
    except Exception as e:  # noqa: BLE001 - graph boundary, must not crash the loop
        return {
            **state,
            "parsed": None,
            "attempts": state["attempts"] + 1,
            "error": f"llm_call_failed: {e}",
        }


def validate_node(state: GraphState) -> GraphState:
    # parse_node already failed; keep its error so routing sees it
    if state.get("parsed") is None:
        return state
    try:
        candidate = ParsedUtterance(
            transcript=state["transcript"],
            location=state["location"],
            **state["parsed"],
        )
        return {**state, "parsed": candidate.model_dump(), "error": None}
    except ValidationError as e:
        return {
            **state,
            "parsed": None,
            "attempts": state["attempts"] + 1,
            "error": f"schema_validation_failed: {e}",
        }


def fallback_node(state: GraphState) -> GraphState:
    result = on_device_parse(state["transcript"], state["location"])
    return {
        **state,
        "parsed": result.model_dump(),
        "error": None,
        "source": "on_device_fallback",
    }


def _route_after_validate(state: GraphState) -> str:
    if state.get("error") is None:
        return "done"
    if state["attempts"] < settings.MAX_CLOUD_RETRIES:
        return "retry"
    return "fallback"


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("parse", parse_node)
    graph.add_node("validate", validate_node)
    graph.add_node("fallback", fallback_node)

    graph.set_entry_point("parse")
    graph.add_edge("parse", "validate")
    graph.add_conditional_edges(
        "validate",
        _route_after_validate,
        {"retry": "parse", "fallback": "fallback", "done": END},
    )
    graph.add_edge("fallback", END)
    return graph.compile()


_compiled_graph = build_graph()


async def parse_conversation(
    transcript: str, location: Optional[dict]
) -> tuple[dict, str]:
    """Public entry point used by the orchestrator.

    Returns (parsed_dict, source) where source is "llm" or "on_device_fallback".
    """
    initial: GraphState = {
        "transcript": transcript,
        "location": location,
        "attempts": 0,
        "parsed": None,
        "error": None,
        "source": None,
    }
    final_state = await _compiled_graph.ainvoke(initial)
    return final_state["parsed"], final_state["source"]