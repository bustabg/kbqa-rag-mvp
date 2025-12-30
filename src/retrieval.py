from __future__ import annotations
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss
from .embedding import embed_texts

def search(
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    embedder,
    query: str,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    qv = embed_texts(embedder, [query], batch_size=1)
    scores, ids = index.search(qv, top_k)
    results: List[Dict[str, Any]] = []
    for score, idx in zip(scores[0].tolist(), ids[0].tolist()):
        if idx < 0 or idx >= len(chunks):
            continue
        c = dict(chunks[idx])
        c["score"] = float(score)
        results.append(c)
    return results
