"""Phase 4: ChromaDB knowledge-base builder and semantic retrieval."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import chromadb

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CHUNKS_FILE,
    TOP_K,
)
from src.embeddings import get_embedding_function


def get_chroma_client(chroma_dir: Path = CHROMA_DIR) -> chromadb.PersistentClient:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def build_vector_store(
    chunks_file: Path = CHUNKS_FILE,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    reset: bool = True,
) -> int:
    """Build or rebuild the ChromaDB collection from processed JSONL chunks."""
    if not chunks_file.exists():
        raise FileNotFoundError(
            f"Processed chunks file not found: {chunks_file}. Run `python -m src.ingestion` first."
        )

    records: List[Dict] = []
    with chunks_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        raise ValueError("No chunks found in chunks.jsonl. Add approved PDFs to data/sources/ and re-run ingestion.")

    client = get_chroma_client(chroma_dir)
    embed_fn = get_embedding_function()

    if reset:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
    )

    batch_size = 100
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        collection.upsert(
            ids=[r["id"] for r in batch],
            documents=[r["text"] for r in batch],
            metadatas=[
                {
                    "source_file": r["source_file"],
                    "category": r["category"],
                    "page_number": int(r["page_number"]),
                    "chunk_index": int(r["chunk_index"]),
                }
                for r in batch
            ],
        )

    return len(records)


def retrieve_chunks(
    query: str,
    top_k: int = TOP_K,
    category: Optional[str] = None,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> List[Dict]:
    """Query ChromaDB and return ranked chunks with source metadata."""
    client = get_chroma_client(chroma_dir)
    embed_fn = get_embedding_function()
    try:
        collection = client.get_collection(name=collection_name, embedding_function=embed_fn)
    except Exception:
        return []

    where_filter = {"category": category} if category and category != "all" else None

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    hits: List[Dict] = []
    for doc, meta, dist in zip(docs, metas, dists):
        hits.append(
            {
                "text": doc,
                "source_file": meta.get("source_file", "Unknown"),
                "category": meta.get("category", "general"),
                "page_number": meta.get("page_number", 1),
                "distance": float(dist),
            }
        )
    return hits


def collection_count(
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> int:
    """Return number of chunks currently stored in ChromaDB (0 if unbuilt)."""
    try:
        client = get_chroma_client(chroma_dir)
        col = client.get_collection(name=collection_name)
        return col.count()
    except Exception:
        return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or query the ChromaDB knowledge base.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild ChromaDB from data/processed/chunks.jsonl")
    parser.add_argument("--query", type=str, default=None, help="Run a test retrieval query")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    if args.rebuild:
        count = build_vector_store()
        print(f"ChromaDB build complete: indexed {count} chunks.")

    if args.query:
        matches = retrieve_chunks(args.query, top_k=args.top_k)
        if not matches:
            print("No results found (is ChromaDB built?).")
        for idx, m in enumerate(matches, start=1):
            print(f"[{idx}] {m['source_file']} (p.{m['page_number']}, dist={m['distance']:.3f})")
            print(m["text"][:300] + ("..." if len(m["text"]) > 300 else ""))
            print("-" * 50)
