"""
Mock LLM injection for tests and fallback response when the real LLM fails.
The main LLM call is done in graph.py via LangChain ChatOpenAI.
"""
import json
from pathlib import Path
from typing import Any, Callable


def _load_env():
    """Load .env from AcmeCloud root so OPENAI_API_KEY is set when running from any cwd."""
    try:
        from dotenv import load_dotenv
        root = Path(__file__).resolve().parent.parent
        load_dotenv(root / ".env")
        return
    except ImportError:
        pass
    root = Path(__file__).resolve().parent.parent
    env_file = root / ".env"
    if env_file.exists():
        import os
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    key, value = key.strip(), value.strip().strip("'\"")
                    if key and key not in os.environ:
                        os.environ[key] = value


_load_env()


def _ensure_schema(out: dict[str, Any]) -> dict[str, Any]:
    """Ensure required keys exist."""
    return {
        "final_answer": out.get("final_answer", ""),
        "citations": out.get("citations") if isinstance(out.get("citations"), list) else [],
        "assumptions": out.get("assumptions") if isinstance(out.get("assumptions"), list) else [],
        "memory_updates": out.get("memory_updates") if isinstance(out.get("memory_updates"), list) else [],
        "tool_calls": out.get("tool_calls") if isinstance(out.get("tool_calls"), list) else [],
    }


def _fallback_response(user_message: str, kb_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """When LLM fails: return a minimal response citing first chunk."""
    if not kb_chunks:
        return _ensure_schema({
            "final_answer": "I don't have enough information in the knowledge base to answer that. Could you clarify?",
            "citations": [],
            "assumptions": ["No KB excerpts were found."],
            "memory_updates": [],
            "tool_calls": [{"tool": "search_kb", "input": user_message}],
        })
    c = kb_chunks[0]
    return _ensure_schema({
        "final_answer": "Based on the knowledge base: " + c["text"][:200] + "... (Please configure OPENAI_API_KEY for full answers.)",
        "citations": [{"file": c["file"], "lines": c["lines"]}],
        "assumptions": ["LLM not available; showing first retrieved excerpt."],
        "memory_updates": [],
        "tool_calls": [{"tool": "search_kb", "input": user_message}],
    })


_mock_llm: Callable[..., dict[str, Any]] | None = None


def inject_mock_llm(fn: Callable[..., dict[str, Any]] | None) -> None:
    global _mock_llm
    _mock_llm = fn


def get_mock_llm() -> Callable[..., dict[str, Any]] | None:
    return _mock_llm
