"""
rca_mapper.py
Converts user form input → structured RCA tag scores.
Strategy: rule-based scoring + LLM refinement.
"""

from __future__ import annotations
import json
import os
from openai import AzureOpenAI

# ── Fixed RCA tag vocabulary ──────────────────────────────────────────────────
RCA_TAGS = [
    "lack_of_clarity",
    "weak_positioning",
    "weak_value_prop",
    "weak_offer",
    "pricing_confusion",
    "cta_friction",
    "low_trust",
    "no_social_proof",
    "poor_distribution",
    "no_automation",
    "tool_overload",
    "integration_gap",
    "skill_gap",
    "budget_constraint",
    "low_tracking",
]

# ── Rule-based seed scores ────────────────────────────────────────────────────
DOMAIN_RULES: dict[str, list[str]] = {
    "pricing": ["pricing_confusion", "weak_offer", "cta_friction"],
    "offer": ["weak_offer", "pricing_confusion"],
    "content": ["weak_positioning", "poor_distribution", "lack_of_clarity"],
    "onboarding": ["lack_of_clarity", "no_automation", "integration_gap"],
    "retention": ["no_automation", "low_trust", "integration_gap"],
    "orm": ["low_trust", "no_social_proof", "weak_positioning"],
    "lead": ["poor_distribution", "weak_positioning", "low_tracking"],
    "conversion": ["cta_friction", "weak_offer", "low_trust"],
    "seo": ["poor_distribution", "weak_positioning", "low_tracking"],
    "analytics": ["low_tracking", "integration_gap"],
    "automation": ["no_automation", "integration_gap", "tool_overload"],
}

CONSTRAINT_RULES: dict[str, list[str]] = {
    "low_budget": ["budget_constraint"],
    "non_tech": ["skill_gap", "tool_overload"],
    "quick_win": ["low_tracking", "cta_friction"],
}


def _rule_seed(domain: str, task: str, constraints: list[str]) -> dict[str, int]:
    scores: dict[str, int] = {tag: 0 for tag in RCA_TAGS}

    text = (domain + " " + task).lower()
    for keyword, tags in DOMAIN_RULES.items():
        if keyword in text:
            for tag in tags:
                scores[tag] += 2

    for constraint in constraints:
        for keyword, tags in CONSTRAINT_RULES.items():
            if keyword in constraint.lower():
                for tag in tags:
                    scores[tag] += 1

    return scores


def _llm_refine(
    user_input: dict,
    seed_scores: dict[str, int],
    azure_client: AzureOpenAI,
    deployment: str,
) -> dict[str, int]:
    """Ask Azure GPT to adjust seed scores based on full user context."""

    system_prompt = (
        "You are an expert business analyst performing Root Cause Analysis (RCA). "
        "You will receive a user's business problem description and a seed score dict mapping "
        "RCA tags to scores (0-5). Adjust the scores based on the full context. "
        "Return ONLY valid JSON with the same keys, integer scores 0-5. No explanation."
    )

    user_prompt = f"""
User Input:
{json.dumps(user_input, indent=2)}

Seed Scores:
{json.dumps(seed_scores, indent=2)}

Allowed RCA Tags: {RCA_TAGS}

Return adjusted scores as JSON only.
"""

    resp = azure_client.chat.completions.create(
        model=deployment,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )

    try:
        adjusted = json.loads(resp.choices[0].message.content)
        return {tag: int(adjusted.get(tag, seed_scores[tag])) for tag in RCA_TAGS}
    except Exception:
        return seed_scores


def map_rca(
    user_input: dict,
    azure_client: AzureOpenAI,
    deployment: str,
    llm_refine: bool = True,
) -> dict[str, int]:
    """
    Main entry point.

    user_input keys:
        outcome     : str  — Lead Gen / Conversion / Retention / ORM
        domain      : str  — Pricing / Content / Onboarding / ORM
        task        : str  — specific problem statement
        constraints : list[str]  — ["low_budget", "non_tech", "quick_win"]

    Returns dict of {rca_tag: score} sorted descending.
    """
    raw_constraints = user_input.get("constraints", [])
    if isinstance(raw_constraints, dict):
        constraint_list: list[str] = []
        if raw_constraints.get("budget") == "low":
            constraint_list.append("low_budget")
        if raw_constraints.get("team_skill") == "low":
            constraint_list.append("non_tech")
        if raw_constraints.get("timeline") == "quick_win":
            constraint_list.append("quick_win")
    else:
        constraint_list = list(raw_constraints)

    seed = _rule_seed(
        domain=user_input.get("domain", ""),
        task=user_input.get("task", ""),
        constraints=constraint_list,
    )

    if llm_refine:
        final = _llm_refine(user_input, seed, azure_client, deployment)
    else:
        final = seed

    return dict(sorted(final.items(), key=lambda x: x[1], reverse=True))
