import math
import pandas as pd
import chromadb
from datetime import datetime

def ingest_marketplace_metrics(xlsx_path: str, client_name: str):
    df = pd.read_excel(xlsx_path)

    if "marketplace" not in df.columns or "data-points" not in df.columns:
        raise ValueError(f"Expected columns: marketplace, data-points. Found: {list(df.columns)}")

    df["marketplace"] = df["marketplace"].astype(str).str.strip()
    df["data-points"] = pd.to_numeric(df["data-points"], errors="coerce")

    df = df.dropna(subset=["marketplace", "data-points"]).copy()
    df = df[df["marketplace"].str.len() > 0].copy()

    ts = datetime.utcnow().isoformat()

    # Build one canonical “facts table” document for reporting
    rows = []
    for _, r in df.iterrows():
        mp = r["marketplace"]
        val = int(r["data-points"]) if not math.isnan(r["data-points"]) else None
        if val is None:
            continue
        rows.append((mp, val))

    rows.sort(key=lambda x: x[1], reverse=True)

    # Markdown table (report-friendly)
    table_lines = ["| Marketplace | Data Points |", "|---|---:|"]
    for mp, val in rows:
        table_lines.append(f"| {mp} | {val} |")

    doc_text = "MARKETPLACE PRESENCE METRICS (from Data_scraping.xlsx)\n\n" + "\n".join(table_lines)

    # Save into Chroma as ONE chunk (no need multiple chunks for pure numbers)
    db = chromadb.PersistentClient(path="./chroma_store")
    col = db.get_or_create_collection("ikshan")

    chunk_id = f"{client_name}_marketplace_metrics_table"

    col.upsert(
        ids=[chunk_id],
        documents=[doc_text],
        metadatas=[{
            "client": client_name,
            "source_type": "marketplace_metrics",
            "page_type": "marketplace",
            "section": "metrics_table",
            "timestamp": ts,
            "file_path": xlsx_path
        }]
    )

    print(f"✅ Ingested marketplace metrics table: {len(rows)} rows")

if __name__ == "__main__":
    ingest_marketplace_metrics("data/Data_scraping.xlsx", client_name="exchange")
