from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List

from .embedding import load_embedder
from .indexing import load_index
from .retrieval import search
from .prompts import build_prompt
from .ollama_client import ollama_generate

@dataclass
class RAGPipeline:
    index_dir: str
    embed_model: str
    ollama_model: str
    ollama_base_url: str
    top_k: int
    temperature: float = 0.2
    num_predict: int | None = None
    timeout_sec: int = 300

    def __post_init__(self):
        self.embedder = load_embedder(self.embed_model)
        self.index, self.chunks = load_index(self.index_dir)

    def ask(self, question: str) -> Dict[str, Any]:
        retrieved = search(self.index, self.chunks, self.embedder, question, top_k=self.top_k)
        prompt = build_prompt(question, retrieved)
        answer = ollama_generate(
            prompt=prompt,
            model=self.ollama_model,
            base_url=self.ollama_base_url,
            temperature=self.temperature,
            num_predict=self.num_predict,
            timeout_sec=self.timeout_sec,
        )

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
