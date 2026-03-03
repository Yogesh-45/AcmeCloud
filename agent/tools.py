"""
KB search and calc tools. All policy facts must be grounded via search_kb.
"""
import re
from pathlib import Path
from typing import Any


def search_kb(kb_path: str, query: str, top_k: int = 15) -> list[dict[str, Any]]:
    """
    Search the knowledge base for relevant passages. Returns list of chunks with
    file path (relative to kb_path), line range, and text.
    """
    kb = Path(kb_path)
    if not kb.is_dir():
        return []

    # Collect all (file, line_no, line_text) from .md files
    lines_by_file: dict[str, list[tuple[int, str]]] = {}
    for f in sorted(kb.glob("*.md")):
        rel = f.relative_to(kb)
        file_lines = []
        with open(f, "r", encoding="utf-8") as fp:
            for i, line in enumerate(fp, 1):
                file_lines.append((i, line.rstrip()))
        lines_by_file[rel.as_posix()] = file_lines

    # Simple scoring: keyword overlap (case-insensitive) + phrase presence
    q_lower = query.lower()
    q_words = set(re.findall(r"\w+", q_lower))
    scored: list[tuple[float, str, int, int, str]] = []

    for rel_path, file_lines in lines_by_file.items():
        for start in range(len(file_lines)):
            for span in [1, 2, 3]:  # 1–3 line chunks
                end_idx = min(start + span, len(file_lines))
                segment = file_lines[start:end_idx]
                line_nos = [t[0] for t in segment]
                text = " ".join(t[1] for t in segment)
                text_lower = text.lower()
                score = 0.0
                for w in q_words:
                    if len(w) > 1 and w in text_lower:
                        score += 1.0
                if q_lower in text_lower or any(phrase in text_lower for phrase in q_lower.split() if len(phrase) > 2):
                    score += 2.0
                if score > 0:
                    scored.append((score, rel_path, line_nos[0], line_nos[-1], text))

    # Dedupe by (file, line range), keep highest score
    by_key: dict[tuple[str, int, int], tuple[float, str]] = {}
    for s, path, L, R, text in scored:
        key = (path, L, R)
        if key not in by_key or by_key[key][0] < s:
            by_key[key] = (s, text)

    # Sort by score desc and return top_k
    out = []
    for (path, L, R), (score, text) in sorted(by_key.items(), key=lambda x: -x[1][0])[: top_k * 2]:
        out.append({
            "file": path,
            "lines": f"{L}-{R}",
            "line_start": L,
            "line_end": R,
            "text": text,
        })
    return out[:top_k]


def calc(expression: str) -> str:
    """
    Safe calculator for pricing (e.g. "99 + 2*5 + 25" -> "134").
    Only allow numbers and + - * / ( ) .
    """
    expression = "".join(c for c in expression if c in "0123456789+-*/(). ")
    try:
        result = eval(expression)
        return str(round(result, 2) if isinstance(result, float) else result)
    except Exception:
        return "error"
