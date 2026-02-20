"""
report_writer.py
Builds the final Ikshan premium markdown report via Azure GPT-4.
"""

from __future__ import annotations
import json
from openai import AzureOpenAI


SYSTEM_PROMPT = """
You are Ikshan, a senior AI business strategist producing a premium diagnostic report.
You MUST follow this EXACT output format in markdown:

---

# 🔍 Ikshan Diagnostic Report

## 1. RCA Diagnosis — What's Broken & Why
List the top root causes with confidence level (High / Medium / Low).
Cite evidence chunk_ids where applicable.

## 2. Primary AI Pathway
Step-by-step pipeline Ikshan ran:
1. Step name → what was extracted
2. Step name → what was found
...

## 3. Recommended Tool Stack

### ✅ Primary Stack (Best Fit)
For each tool:
- **Tool Name** (Category) — Score: X.XX
  - Solves: [rca_tag1, rca_tag2]
  - Why: one sentence explanation tied to evidence
  - Track: key metric to measure success

### 💰 Low Budget Alternative
List 1–2 freemium options if applicable.

### 🏢 Enterprise Alternative
List 1–2 premium/enterprise options if applicable.

## 4. Action Plan
- **Day 1:** Setup actions
- **Day 2–3:** Implementation steps
- **Week 2:** Measurement & iteration

## 5. Evidence Citations
List each evidence chunk used: chunk_id → what it told us

---

Be specific, evidence-driven, and avoid generic LLM fluff.
Every tool recommendation MUST map to a specific RCA tag and evidence chunk.
"""


def write_report(
    user_input: dict,
    rca_scores: dict[str, int],
    ranked_tools: list[dict],
    evidence_chunks: list[dict],
    azure_client: AzureOpenAI,
    deployment: str,
) -> dict:
    """
    Produces the final Ikshan report.

    Returns:
        {
            "report_markdown": str,
            "citations": list[str],
            "top_rca_tags": list[str],
            "tool_stack": list[str],
        }
    """
    top_rca = [tag for tag, score in rca_scores.items() if score > 0][:5]
    top_tools = ranked_tools[:5]

    evidence_text = "\n\n".join(
        f"[{e['chunk_id']}] {e['text'][:400]}" for e in evidence_chunks
    )

    tool_summary = json.dumps(
        [
            {
                "tool": t["tool_name"],
                "score": t["_final_score"],
                "breakdown": t["_score_breakdown"],
                "solves_rca": t["solves_rca"],
                "category": t["category"],
            }
            for t in top_tools
        ],
        indent=2,
    )

    user_prompt = f"""
## User Business Context
{json.dumps(user_input, indent=2)}

## RCA Tag Scores (top causes)
{json.dumps(dict(list(rca_scores.items())[:8]), indent=2)}

## Ranked Tool Stack
{tool_summary}

## Evidence from Ikshan Pipeline
{evidence_text if evidence_text else "No crawled evidence available yet."}

Write the full Ikshan Diagnostic Report now.
"""

    resp = azure_client.chat.completions.create(
        model=deployment,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=2500,
    )

    report_md = resp.choices[0].message.content
    citations = [e["chunk_id"] for e in evidence_chunks]
    tool_names = [t["tool_name"] for t in top_tools]

    return {
        "report_markdown": report_md,
        "citations": citations,
        "top_rca_tags": top_rca,
        "tool_stack": tool_names,
    }
