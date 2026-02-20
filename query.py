"""
query.py
Ikshan RCA Intelligence Pipeline — full orchestration.

Flow:
  User Input → RCA Mapper → Tool Retriever → Tool Ranker → Evidence Fetch → Report Writer
"""

from __future__ import annotations
import os
import chromadb
from sentence_transformers import SentenceTransformer
from openai import AzureOpenAI

from engine.rca_mapper import map_rca
from engine.tool_retriever import retrieve_tools
from engine.tool_ranker import rank_tools
from engine.report_writer import write_report

# ── Shared clients (init once) ────────────────────────────────────────────────
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

azure_client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
)
AZURE_DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]

db = chromadb.PersistentClient(path="./chroma_store")
col = db.get_or_create_collection("ikshan")


# ── Evidence fetcher ──────────────────────────────────────────────────────────
def _fetch_evidence(client: str, task: str, top_k: int = 4) -> list[dict]:
    q_emb = embed_model.encode([task], normalize_embeddings=True).tolist()
    try:
        res = col.query(
            query_embeddings=q_emb,
            n_results=top_k,
            where={"client": client},
            include=["documents", "metadatas"],
        )
        chunks = []
        for cid, doc, meta in zip(res["ids"][0], res["documents"][0], res["metadatas"][0]):
            chunks.append({"chunk_id": cid, "text": doc, "metadata": meta})
        return chunks
    except Exception:
        return []


# ── Main pipeline ─────────────────────────────────────────────────────────────
def run_diagnosis(user_input: dict) -> dict:
    """
    user_input schema:
    {
        "client":        str,   # client identifier (for ChromaDB filter)
        "outcome":       str,   # Lead Gen / Conversion / Retention / ORM
        "domain":        str,   # Pricing / Content / Onboarding / ORM
        "task":          str,   # specific problem
        "industry":      str,   # optional
        "audience":      str,   # optional
        "constraints": {
            "budget":     str,  # low / medium / high
            "team_skill": str,  # low / medium / high
            "timeline":   str,  # quick_win / full_system
        },
        "current_stack": list[str]  # tools already in use
    }
    """

    client = user_input.get("client", "default")
    task = user_input.get("task", "")
    constraints = user_input.get("constraints", {})
    current_stack = user_input.get("current_stack", [])

    # Step 1: RCA Mapping
    rca_scores = map_rca(
        user_input=user_input,
        azure_client=azure_client,
        deployment=AZURE_DEPLOYMENT,
        llm_refine=True,
    )

    # Step 2: Tool Retrieval
    candidates = retrieve_tools(
        rca_scores=rca_scores,
        task=task,
        constraints=constraints,
        kb_path="data/tool_knowledge_base.json",
    )

    # Step 3: Tool Ranking
    ranked_tools = rank_tools(
        candidates=candidates,
        rca_scores=rca_scores,
        task=task,
        current_stack=current_stack,
    )

    # Step 4: Evidence Fetch from ChromaDB
    evidence = _fetch_evidence(client=client, task=task, top_k=4)

    # Step 5: Report Generation
    report = write_report(
        user_input=user_input,
        rca_scores=rca_scores,
        ranked_tools=ranked_tools,
        evidence_chunks=evidence,
        azure_client=azure_client,
        deployment=AZURE_DEPLOYMENT,
    )

    return {
        "rca_scores": rca_scores,
        "ranked_tools": [
            {
                "tool_name": t["tool_name"],
                "category": t["category"],
                "final_score": t["_final_score"],
                "score_breakdown": t["_score_breakdown"],
                "solves_rca": t["solves_rca"],
                "rca_overlap": t.get("_rca_overlap", []),
            }
            for t in ranked_tools
        ],
        "evidence_count": len(evidence),
        **report,
    }
