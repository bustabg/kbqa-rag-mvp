from __future__ import annotations
import os, json
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Cosine similarity search using normalized embeddings + inner product."""
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be 2D (n, dim)")
    n, dim = embeddings.shape
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

def save_index(out_dir: str, index: faiss.Index, chunks: List[Dict[str, Any]], manifest: Dict[str, Any]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(out_dir, "faiss.index"))
    with open(os.path.join(out_dir, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

def load_index(index_dir: str):
    idx_path = os.path.join(index_dir, "faiss.index")
    chunks_path = os.path.join(index_dir, "chunks.jsonl")
    if not os.path.exists(idx_path) or not os.path.exists(chunks_path):
        raise FileNotFoundError("Index not found. Run scripts/build_index.py first.")
    index = faiss.read_index(idx_path)
    chunks = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return index, chunks
