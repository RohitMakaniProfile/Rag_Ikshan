"""
tool_retriever.py
Fetches candidate tools from the Tool Knowledge Base
matching RCA tags + user constraints.
"""

from __future__ import annotations
import json
from pathlib import Path


def load_tool_kb(kb_path: str = "data/tool_knowledge_base.json") -> list[dict]:
    with open(kb_path) as f:
        return json.load(f)


def retrieve_tools(
    rca_scores: dict[str, int],
    task: str,
    constraints: dict,
    kb_path: str = "data/tool_knowledge_base.json",
    top_n_rca_tags: int = 5,
) -> list[dict]:
    """
    Filter tool cards by:
    1. RCA tag overlap (top N active tags)
    2. Skill level constraint
    3. Budget constraint

    Returns list of matching tool card dicts.
    """
    tools = load_tool_kb(kb_path)

    active_tags = [
        tag for tag, score in rca_scores.items() if score > 0
    ][:top_n_rca_tags]

    skill_level = constraints.get("team_skill", "any")
    budget = constraints.get("budget", "any")

    SKILL_ORDER = {"low": 0, "medium": 1, "high": 2, "any": 99}
    max_skill = SKILL_ORDER.get(skill_level, 99)

    candidates = []
    for tool in tools:
        tool_rca = set(tool.get("solves_rca", []))
        overlap = tool_rca & set(active_tags)
        if not overlap:
            continue

        tool_skill = SKILL_ORDER.get(tool.get("skill_level", "high"), 2)
        if max_skill < 99 and tool_skill > max_skill:
            continue

        if budget == "low" and tool.get("pricing") == "paid":
            continue

        candidates.append({**tool, "_rca_overlap": list(overlap), "_overlap_count": len(overlap)})

    candidates.sort(key=lambda x: x["_overlap_count"], reverse=True)
    return candidates
