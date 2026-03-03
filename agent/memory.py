"""
Persistent memory: load/save to disk for reuse across turns.
"""
import json
from pathlib import Path
from typing import Any


def load_memory(out_dir: str) -> dict[str, Any]:
    path = Path(out_dir) / "memory.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_memory(out_dir: str, memory: dict[str, Any]) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / "memory.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2)
