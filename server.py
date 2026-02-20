import os
from fastapi import FastAPI
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
from openai import AzureOpenAI

from query import run_diagnosis

# ---------------------------
# App init
# ---------------------------
app = FastAPI(title="Ikshan RAG Service", version="0.3")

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
# Azure OpenAI client
# ---------------------------
azure_client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
)
AZURE_DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]


# ---------------------------
# Schemas (existing)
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
# NEW: /diagnose schemas
# ---------------------------
class ConstraintsInput(BaseModel):
    budget: str = "medium"        # low / medium / high
    team_skill: str = "medium"    # low / medium / high
    timeline: str = "quick_win"   # quick_win / full_system

class DiagnoseReq(BaseModel):
    client: str
    outcome: str
    domain: str
    task: str
    industry: str = ""
    audience: str = ""
    constraints: ConstraintsInput = ConstraintsInput()
    current_stack: list[str] = []

class DiagnoseResp(BaseModel):
    rca_scores: dict[str, int]
    ranked_tools: list[dict]
    evidence_count: int
    report_markdown: str
    citations: list[str]
    top_rca_tags: list[str]
    tool_stack: list[str]


# ---------------------------
# Router (existing MVP)
# ---------------------------
def route(question: str) -> str:
    q = question.lower()
    if any(k in q for k in ["marketplace", "app store", "google play", "ms store", "zapier", "gpt", "workspace"]):
        return "marketplace_metrics"
    return "website"


# ---------------------------
# /query (existing)
# ---------------------------
@app.post("/query", response_model=QueryResp)
def query(req: QueryReq):
    st = req.source_type or route(req.question)
    where = {"$and": [{"client": req.client}, {"source_type": st}]}
    q_emb = embed_model.encode([req.question], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=q_emb, n_results=req.top_k, where=where, include=["documents", "metadatas"])
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    ids = res["ids"][0]
    evidence = [EvidenceItem(chunk_id=cid, text=doc, metadata=meta) for cid, doc, meta in zip(ids, docs, metas)]
    return QueryResp(
        answer_hint=(
            "Use ONLY the evidence chunks above to answer. "
            "If evidence is insufficient, say 'Not enough evidence found.' "
            "Cite chunk_id(s) for each claim."
        ),
        evidence=evidence,
    )


# ---------------------------
# /answer (completed)
# ---------------------------
@app.post("/answer", response_model=AnswerResp)
def answer(req: AnswerReq):
    st = req.source_type or route(req.question)
    where = {"$and": [{"client": req.client}, {"source_type": st}]}
    q_emb = embed_model.encode([req.question], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=q_emb, n_results=req.top_k, where=where, include=["documents", "metadatas"])
    docs = res["documents"][0]
    ids = res["ids"][0]
    evidence_text = "\n\n".join(f"[{cid}] {doc}" for cid, doc in zip(ids, docs))

    messages = [
        {
            "role": "system",
            "content": (
                "You are Ikshan, an AI business analyst. "
                "Answer using ONLY the provided evidence. Cite chunk_ids for every claim."
            ),
        },
        {"role": "user", "content": f"Evidence:\n{evidence_text}\n\nQuestion: {req.question}"},
    ]
    resp = azure_client.chat.completions.create(model=AZURE_DEPLOYMENT, messages=messages, temperature=0.2)
    return AnswerResp(answer=resp.choices[0].message.content, citations=ids, used_source_type=st)


# ---------------------------
# /diagnose — Full RCA Intelligence Pipeline
# ---------------------------
@app.post("/diagnose", response_model=DiagnoseResp)
def diagnose(req: DiagnoseReq):
    user_input = {
        "client": req.client,
        "outcome": req.outcome,
        "domain": req.domain,
        "task": req.task,
        "industry": req.industry,
        "audience": req.audience,
        "constraints": req.constraints.model_dump(),
        "current_stack": req.current_stack,
    }
    result = run_diagnosis(user_input)
    return DiagnoseResp(**result)
