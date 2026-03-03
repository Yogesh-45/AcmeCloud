"""
Run a fixture conversation: for each turn, run the LangGraph agent (retrieve -> generate -> validate),
which uses LangChain for LLM + structured output and persistent memory (memory.json).
"""
import json
from pathlib import Path
from typing import Any

from .graph import build_graph, run_graph_turn


def run_turn(
    user_message: str,
    kb_path: str,
    out_dir: str,
    conversation_history: list[dict[str, str]],
    turn_index: int,
    graph=None,
) -> dict[str, Any]:
    """
    Process one user message via the LangGraph agent (retrieve -> generate -> validate).
    Returns the answer dict for this turn. Outputs are written by the graph's validate node.
    """
    return run_graph_turn(
        user_message=user_message,
        kb_path=kb_path,
        out_dir=out_dir,
        conversation_history=conversation_history,
        graph=graph,
    )


def run_fixture(fixture_path: str, kb_path: str, out_dir: str) -> list[dict[str, Any]]:
    """
    Run a fixture file (JSON array of user messages) through the LangGraph agent.
    Returns list of answer dicts per turn.
    Only answer.json, answer.md, and memory.json are written to out_dir (each turn overwrites them).
    """
    with open(fixture_path, "r", encoding="utf-8") as f:
        messages = json.load(f)
    if not isinstance(messages, list):
        messages = [messages]

    graph = build_graph()
    results = []
    conversation_history: list[dict[str, str]] = []

    for i, user_message in enumerate(messages):
        msg = user_message if isinstance(user_message, str) else user_message.get("user", str(user_message))
        answer = run_turn(msg, kb_path, out_dir, conversation_history, i, graph=graph)
        results.append(answer)
        conversation_history.append({"role": "user", "content": msg})
        conversation_history.append({"role": "assistant", "content": answer.get("final_answer", "")})

    return results
