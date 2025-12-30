from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class Chunk:
    doc_id: str
    page_start: int
    page_end: int
    chunk_id: str
    text: str

def split_text_by_chars(
    text: str,
    max_chars: int = 4000,
    overlap_chars: int = 300,
    min_chars: int = 200,
) -> List[str]:
    """Simple sliding-window splitter on characters.
    Keeps overlap so answers can reference contiguous information.
    """
    t = (text or "").strip()
    if not t:
        return []
    if len(t) <= max_chars:
        return [t]

    out = []
    start = 0
    while start < len(t):
        end = min(len(t), start + max_chars)
        chunk = t[start:end].strip()
        if len(chunk) >= min_chars:
            out.append(chunk)
        if end == len(t):
            break
        # move forward with overlap
        start = max(0, end - overlap_chars)
    return out

def chunks_from_page(
    doc_id: str,
    page: int,
    page_text: str,
    max_chars: int = 4000,
    overlap_chars: int = 300,
    min_chars: int = 200,
) -> List[Chunk]:
    parts = split_text_by_chars(
        page_text,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        min_chars=min_chars,
    )
    chunks: List[Chunk] = []
    for j, part in enumerate(parts):
        cid = f"{doc_id}::p{page}::c{j}"
        chunks.append(
            Chunk(
                doc_id=doc_id,
                page_start=page,
                page_end=page,
                chunk_id=cid,
                text=part,
            )
        )
    return chunks
