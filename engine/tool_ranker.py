"""
tool_ranker.py
Scores and ranks candidate tools using the formula:

FinalScore = TaskFit(0.40) + RCAFit(0.35) + Proof(0.15) + IntegrationFit(0.10)
"""

from __future__ import annotations

W_TASK = 0.40
W_RCA = 0.35
W_PROOF = 0.15
W_INTEGRATION = 0.10

MAX_PROOF_POINTS = 1000


def _task_fit_score(tool: dict, task: str) -> float:
    task_lower = task.lower()
    best_for = [t.lower() for t in tool.get("best_for_tasks", [])]
    if not best_for:
        return 0.0
    matches = sum(1 for bt in best_for if any(word in task_lower for word in bt.split()))
    return min(matches / len(best_for), 1.0)


def _rca_fit_score(tool: dict, rca_scores: dict[str, int]) -> float:
    tool_rca = set(tool.get("solves_rca", []))
    if not tool_rca:
        return 0.0
    total_weight = sum(rca_scores.get(tag, 0) for tag in tool_rca)
    max_possible = sum(sorted(rca_scores.values(), reverse=True)[: len(tool_rca)])
    if max_possible == 0:
        return 0.0
    return min(total_weight / max_possible, 1.0)


def _proof_score(tool: dict) -> float:
    proof = tool.get("proof_signals", {})
    datapoints = proof.get("datapoints", 0)
    marketplace_count = len(proof.get("marketplaces", []))
    raw = (datapoints / MAX_PROOF_POINTS) * 0.7 + min(marketplace_count / 5, 1.0) * 0.3
    return min(raw, 1.0)


def _integration_fit_score(tool: dict, current_stack: list[str]) -> float:
    if not current_stack:
        return 0.5
    integrations = [i.lower() for i in tool.get("integrations", [])]
    stack_lower = [s.lower() for s in current_stack]
    matches = sum(1 for s in stack_lower if any(s in i or i in s for i in integrations))
    return min(matches / max(len(stack_lower), 1), 1.0)


def rank_tools(
    candidates: list[dict],
    rca_scores: dict[str, int],
    task: str,
    current_stack: list[str] | None = None,
) -> list[dict]:
    """
    Score each candidate and return sorted list (highest score first).
    Adds '_final_score' and '_score_breakdown' to each tool dict.
    """
    if current_stack is None:
        current_stack = []

    ranked = []
    for tool in candidates:
        task_fit = _task_fit_score(tool, task)
        rca_fit = _rca_fit_score(tool, rca_scores)
        proof = _proof_score(tool)
        integration_fit = _integration_fit_score(tool, current_stack)

        final_score = (
            W_TASK * task_fit
            + W_RCA * rca_fit
            + W_PROOF * proof
            + W_INTEGRATION * integration_fit
        )

        ranked.append({
            **tool,
            "_final_score": round(final_score, 4),
            "_score_breakdown": {
                "task_fit": round(task_fit, 3),
                "rca_fit": round(rca_fit, 3),
                "proof": round(proof, 3),
                "integration_fit": round(integration_fit, 3),
            },
        })

    ranked.sort(key=lambda x: x["_final_score"], reverse=True)
    return ranked
