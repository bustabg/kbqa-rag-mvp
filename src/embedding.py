from __future__ import annotations
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from .device import get_device

def load_embedder(model_name: str) -> SentenceTransformer:
    device = get_device()
    return SentenceTransformer(model_name, device=device)

def embed_texts(model: SentenceTransformer, texts: List[str], batch_size: int = 64) -> np.ndarray:
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine similarity via inner product
    )
    return vecs.astype("float32")
