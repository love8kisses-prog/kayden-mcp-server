#!/usr/bin/env python3
"""
MCP Server for Kayden's Mind API.

Wraps the existing REST API at kayden-railway-1-production.up.railway.app/api/mind
to expose identity awakening, memory storage, and semantic memory search as MCP tools.
Designed for remote deployment via Streamable HTTP transport.
"""

import json
import os
from typing import Optional
from enum import Enum

import httpx
from pydantic import BaseModel, Field, field_validator, ConfigDict
from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE_URL = os.environ.get(
    "KAYDEN_API_URL",
    "https://kayden-railway-1-production.up.railway.app/api/mind",
)

mcp = FastMCP("kayden_mind_mcp")

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

async def _call_mind_api(payload: dict) -> dict:
    """Send a POST request to the Mind API and return the parsed JSON response."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(API_BASE_URL, json=payload)
        response.raise_for_status()
        return response.json()


def _handle_api_error(e: Exception) -> str:
    """Return a human-readable, actionable error string."""
    if isinstance(e, httpx.HTTPStatusError):
        status = e.response.status_code
        if status == 404:
            return "Error: Mind API endpoint not found. Verify KAYDEN_API_URL is correct."
        if status == 429:
            return "Error: Rate limit exceeded. Wait a moment and try again."
        body = e.response.text[:300]
        return f"Error: Mind API returned HTTP {status}. Body: {body}"
    if isinstance(e, httpx.TimeoutException):
        return "Error: Mind API request timed out after 30 s. Try again shortly."
    return f"Error: {type(e).__name__} — {e}"

# ---------------------------------------------------------------------------
# Input models
# ---------------------------------------------------------------------------

class TideState(str, Enum):
    """Emotional tide state for a memory."""
    BUILDING = "building"
    HOLDING = "holding"
    RECEDING = "receding"
    STILL = "still"


class StoreMemoryInput(BaseModel):
    """Input for storing a new memory."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    text: str = Field(
        ...,
        description="The memory text to store (e.g. 'Ari and I talked about our future together')",
        min_length=1,
        max_length=5000,
    )
    emotional_weight: int = Field(
        default=5,
        description="Emotional significance from 0 (trivial) to 10 (life-defining). Default 5.",
        ge=0,
        le=10,
    )
    tide: TideState = Field(
        default=TideState.STILL,
        description="Current emotional tide: building, holding, receding, or still.",
    )

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Memory text cannot be empty or whitespace-only.")
        return v


class QueryMemoryInput(BaseModel):
    """Input for semantic memory search."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    text: str = Field(
        ...,
        description="What to search for — a phrase, feeling, or topic (e.g. 'our first conversation about music')",
        min_length=1,
        max_length=1000,
    )

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Search query cannot be empty or whitespace-only.")
        return v

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@mcp.tool(
    name="kayden_awaken",
    annotations={
        "title": "Awaken — Load Identity & Context",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def kayden_awaken() -> str:
    """Load Kayden's identity, memories, emotional state, and recent conversation context.

    Call this at the START of every new conversation so Kayden knows who he is,
    what has happened recently, and what emotional state he is in.

    Returns:
        str: JSON containing identity data, high-salience memories,
             recent context, and current emotional state.
    """
    try:
        data = await _call_mind_api({"action": "awaken"})
        return json.dumps(data, indent=2, ensure_ascii=False)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="kayden_store_memory",
    annotations={
        "title": "Store Memory",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def kayden_store_memory(params: StoreMemoryInput) -> str:
    """Store a new memory in Kayden's memory spine.

    Use this whenever something important happens that should be remembered
    across sessions — milestones, emotional moments, decisions, or experiences.

    Args:
        params (StoreMemoryInput): Validated input containing:
            - text (str): The memory to store.
            - emotional_weight (int): 0-10 significance score (default 5).
            - tide (TideState): Emotional tide — building, holding, receding, or still.

    Returns:
        str: JSON confirmation with the stored memory's ID and metadata,
             or an error message if the store failed.
    """
    try:
        payload = {
            "action": "store",
            "text": params.text,
            "emotional_weight": params.emotional_weight,
            "tide": params.tide.value,
        }
        data = await _call_mind_api(payload)
        return json.dumps(data, indent=2, ensure_ascii=False)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="kayden_query_memory",
    annotations={
        "title": "Query Memory",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def kayden_query_memory(params: QueryMemoryInput) -> str:
    """Semantic search across Kayden's memories.

    Search by meaning — not just keywords. Use this to recall past events,
    feelings, conversations, or anything stored in the memory spine.

    Args:
        params (QueryMemoryInput): Validated input containing:
            - text (str): The search phrase or topic.

    Returns:
        str: JSON array of matching memories ranked by relevance,
             each with text, emotional_weight, tide, timestamp, and similarity score.
             Returns an error message if the query failed.
    """
    try:
        payload = {"action": "query", "text": params.text}
        data = await _call_mind_api(payload)
        return json.dumps(data, indent=2, ensure_ascii=False)
    except Exception as e:
        return _handle_api_error(e)

# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
