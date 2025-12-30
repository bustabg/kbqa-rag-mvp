from __future__ import annotations
import os
import fitz  # PyMuPDF
from dataclasses import dataclass
from typing import Iterator, Optional

@dataclass
class PageDoc:
    doc_id: str
    page: int
    text: str

def iter_pdf_pages(pdf_path: str) -> Iterator[PageDoc]:
    """Yield PageDoc(doc_id, page_number_1_based, text) for each page."""
    doc_id = os.path.basename(pdf_path)
    with fitz.open(pdf_path) as doc:
        for i in range(doc.page_count):
            page = doc.load_page(i)
            text = page.get_text("text") or ""
            # Basic cleanup
            text = text.replace("\u00a0", " ").strip()
            yield PageDoc(doc_id=doc_id, page=i + 1, text=text)

def iter_pdfs_in_dir(pdf_dir: str) -> Iterator[str]:
    for root, _, files in os.walk(pdf_dir):
        for fn in files:
            if fn.lower().endswith(".pdf"):
                yield os.path.join(root, fn)
