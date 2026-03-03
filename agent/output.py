"""
Write answer.json, answer.md, and memory.json per output contract.
"""
import json
from pathlib import Path
from typing import Any


def write_outputs(
    out_dir: str,
    answer_json: dict[str, Any],
    answer_md: str,
    memory: dict[str, Any],
) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    # answer.json
    with open(Path(out_dir) / "answer.json", "w", encoding="utf-8") as f:
        json.dump(answer_json, f, indent=2)
    # answer.md
    with open(Path(out_dir) / "answer.md", "w", encoding="utf-8") as f:
        f.write(answer_md)
    # memory.json
    with open(Path(out_dir) / "memory.json", "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2)
