import os
from fastapi import FastAPI
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
from openai import AzureOpenAI

# ---------------------------
# App init (MUST be before decorators)
# ---------------------------
app = FastAPI(title="Ikshan RAG Service", version="0.2")

# ---------------------------
# Embedding model (load once)
# ---------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

# ---------------------------
# Chroma init
# ---------------------------
db = chromadb.PersistentClient(path="./chroma_store")
col = db.get_or_create_collection("ikshan")

# ---------------------------
# Azure OpenAI client (load once)
# ---------------------------
azure_client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
)
AZURE_DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]


# ---------------------------
# Schemas
# ---------------------------
class QueryReq(BaseModel):
    client: str
    question: str
    source_type: str | None = None
    top_k: int = 3


class EvidenceItem(BaseModel):
    chunk_id: str
    text: str
    metadata: dict


class QueryResp(BaseModel):
    answer_hint: str
    evidence: list[EvidenceItem]


class AnswerReq(BaseModel):
    client: str
    question: str
    source_type: str | None = None
    top_k: int = 3


class AnswerResp(BaseModel):
    answer: str
    citations: list[str]
    used_source_type: str


# ---------------------------
# Router (MVP)
# ---------------------------
def route(question: str) -> str:
    q = question.lower()
    if any(k in q for k in ["marketplace", "app store", "google play", "ms store", "zapier", "gpt", "workspace"]):
        return "marketplace_metrics"
    return "website"


# ---------------------------
# /query = Evidence pack
# ---------------------------
@app.post("/query", response_model=QueryResp)
def query(req: QueryReq):
    st = req.source_type or route(req.question)

    where = {
        "$and": [
            {"client": req.client},
            {"source_type": st},
        ]
    }

    q_emb = embed_model.encode([req.question], normalize_embeddings=True).tolist()

    res = col.query(
        query_embeddings=q_emb,
        n_results=req.top_k,
        where=where,
        include=["documents", "metadatas"]
    )

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    ids = res["ids"][0]

    evidence = []
    for cid, doc, meta in zip(ids, docs, metas):
        evidence.append(EvidenceItem(chunk_id=cid, text=doc, metadata=meta))

    return QueryResp(
        answer_hint=(
            "Use ONLY the evidence chunks above to answer. "
            "If evidence is insufficient, say 'Not enough evidence found.' "
            "Cite chunk_id(s) for each claim."
        ),
        evidence=evidence
    )


# ---------------------------
# /answer = Azure LLM answer using evidence
# ---------------------------
@app.post("/answer", response_model=AnswerResp)
def answer(req: AnswerReq):
    # 1) Retrieve evidence
    query_res = query(QueryReq(**req.model_dump()))

    evidence_blocks = []
    for e in query_res.evidence:
        meta = e.metadata or {}
        src = meta.get("file_path") or meta.get("url") or "unknown_source"
        section = meta.get("section", "unknown_section")
        evidence_blocks.append(
            f"[{e.chunk_id}] source={src} section={section}\n{e.text}"
        )

    evidence_text = "\n\n".join(evidence_blocks)

    prompt = f"""
You are an evidence-first business intelligence analyst.

TASK:
Answer the user question strictly using ONLY the evidence provided.

USER QUESTION:
{req.question}

EVIDENCE:
{evidence_text}

RULES (CRITICAL):
- Do NOT add any facts not present in evidence.
- If evidence does not contain the answer, reply exactly: "Not enough evidence found."
- Every important claim must end with citations like [chunk_id].
- Keep it concise (2-6 lines max) unless the user asked for a detailed table.
"""

    completion = azure_client.chat.completions.create(
        model=AZURE_DEPLOYMENT,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    answer_text = completion.choices[0].message.content.strip()

    citations = [e.chunk_id for e in query_res.evidence]
    used_source_type = (query_res.evidence[0].metadata.get("source_type")
                        if query_res.evidence else "unknown")

    return AnswerResp(
        answer=answer_text,
        citations=citations,
        used_source_type=used_source_type
    )
