"""
Pydantic schema for LLM structured output (answer contract).
OpenAI structured output requires every field to have a concrete JSON type (no Any).
"""
from typing import Union

from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    file: str = Field(description="KB file path, e.g. refunds_cancellation.md")
    lines: str = Field(description="Line range, e.g. 4-6")


class MemoryUpdate(BaseModel):
    key: str = Field(description="Memory key, e.g. seats, MAU")
    value: Union[str, int, float, bool] = Field(description="Value to remember (string, number, or boolean)")


class ToolCallRecord(BaseModel):
    tool: str = Field(description="Tool name: search_kb, calc, or other")
    input: str = Field(description="Input passed to the tool")


def _ensure_list_str(v):
    """Normalize assumptions to list[str] (LLM sometimes returns a single string)."""
    if isinstance(v, str):
        return [v] if v.strip() else []
    if isinstance(v, list):
        return [str(x) for x in v]
    return []


class AgentResponse(BaseModel):
    """Structured response from the agent; every policy claim must have a citation."""

    final_answer: str = Field(description="Human-readable answer grounded in the KB excerpts")
    citations: list[Citation] = Field(default_factory=list, description="List of KB file and line references")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made")
    memory_updates: list[MemoryUpdate] = Field(default_factory=list, description="Facts to remember for follow-ups")
    tool_calls: list[ToolCallRecord] = Field(default_factory=list, description="Tools used (for audit)")

    @field_validator("assumptions", mode="before")
    @classmethod
    def assumptions_list(cls, v):
        return _ensure_list_str(v) if v is not None else []
