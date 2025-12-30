from __future__ import annotations
from typing import Dict, Any

from .embedding import load_embedder
from .indexing import load_index
from .retrieval import search
from .prompts import build_prompt
from .ollama_client import ollama_generate
from .config import load_config, cfg_get

def answer_question(
    question: str,
    index_dir: str = "index",
    config_path: str | None = None,
) -> Dict[str, Any]:
    cfg = load_config(config_path)
    embed_model = cfg_get(cfg, "embedding.model", cfg.get("embed_model", "sentence-transformers/all-MiniLM-L6-v2"))
    top_k = int(cfg_get(cfg, "retrieval.top_k", int(cfg.get("retrieval", {}).get("top_k", 6))))

    # Generation settings (Ollama)
    ollama_model = cfg_get(cfg, "generation.model", cfg.get("ollama_model", "llama3.1:8b"))
    ollama_base_url = cfg_get(cfg, "generation.base_url", cfg.get("ollama_base_url", "http://localhost:11434"))
    temperature = float(cfg_get(cfg, "generation.temperature", 0.2))
    num_predict = cfg_get(cfg, "generation.num_predict", None)
    timeout_sec = int(cfg_get(cfg, "generation.timeout_sec", 300))

    embedder = load_embedder(embed_model)
    index, chunks = load_index(index_dir)

    retrieved = search(index, chunks, embedder, question, top_k=top_k)

    # Build prompt with strict grounding
    prompt = build_prompt(question, retrieved)

    answer = ollama_generate(
        prompt=prompt,
        model=ollama_model,
        base_url=ollama_base_url,
        temperature=temperature,
        num_predict=num_predict,
        timeout_sec=timeout_sec,
    )

    # Prepare sources for display (short snippet)
    sources_out = []
    for r in retrieved:
        txt = r.get("text", "")
        snippet = txt[:1200] + ("..." if len(txt) > 1200 else "")
        sources_out.append({
            "doc_id": r.get("doc_id"),
            "page_start": r.get("page_start"),
            "page_end": r.get("page_end"),
            "score": r.get("score"),
            "snippet": snippet,
        })

    return {"answer": answer, "sources": sources_out}
