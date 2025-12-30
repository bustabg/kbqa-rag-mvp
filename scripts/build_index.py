from __future__ import annotations

import os
import argparse
from pathlib import Path

from tqdm import tqdm

from src.pdf_ingest import iter_pdfs_in_dir, iter_pdf_pages
from src.chunking import chunks_from_page
from src.embedding import load_embedder, embed_texts
from src.indexing import build_faiss_index, save_index
from src.config import load_config, cfg_get


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Path to config JSON (optional; defaults to config.json)")
    ap.add_argument("--pdf_dir", default=None, help="Directory with PDF files (overrides config.paths.pdf_dir)")
    ap.add_argument("--out_dir", default=None, help="Where to write index (overrides config.paths.index_dir)")
    ap.add_argument("--embed_model", default=None, help="Overrides config.embedding.model")
    ap.add_argument("--max_chars", type=int, default=None, help="Overrides config.chunking.max_chars")
    ap.add_argument("--overlap_chars", type=int, default=None, help="Overrides config.chunking.overlap_chars")
    ap.add_argument("--min_chars", type=int, default=None, help="Overrides config.chunking.min_chars")
    ap.add_argument("--batch_size", type=int, default=None, help="Overrides config.embedding.batch_size")
    ap.add_argument("--limit_pdfs", type=int, default=0, help="For quick tests: only index first N PDFs (0 = all)")
    ap.add_argument("--limit_pages", type=int, default=0, help="For quick tests: only index first N pages per PDF (0 = all)")
    args = ap.parse_args()

    cfg = load_config(args.config)

    pdf_dir = args.pdf_dir or cfg_get(cfg, "paths.pdf_dir")
    out_dir = args.out_dir or cfg_get(cfg, "paths.index_dir", "index")
    if not pdf_dir:
        raise SystemExit("pdf_dir is required. Provide --pdf_dir or set config.paths.pdf_dir")

    embed_model = args.embed_model or cfg_get(cfg, "embedding.model", "sentence-transformers/all-MiniLM-L6-v2")
    batch_size = int(args.batch_size or cfg_get(cfg, "embedding.batch_size", 64))

    max_chars = int(args.max_chars or cfg_get(cfg, "chunking.max_chars", 4000))
    overlap_chars = int(args.overlap_chars or cfg_get(cfg, "chunking.overlap_chars", 300))
    min_chars = int(args.min_chars or cfg_get(cfg, "chunking.min_chars", 200))
    embedder = load_embedder(embed_model)

    # 1) Collect chunks
    chunks = []
    pdfs = list(iter_pdfs_in_dir(pdf_dir))
    if not pdfs:
        raise SystemExit(f"No PDFs found in: {pdf_dir}")

    if args.limit_pdfs and args.limit_pdfs > 0:
        pdfs = pdfs[:args.limit_pdfs]

    broken = []  # list of dicts: {"pdf": ..., "error": ...}

    pbar = tqdm(pdfs, desc="Reading PDFs")
    for pdf_path in pbar:
        pdf_path = Path(pdf_path)

        # quick skip for empty/tiny files (often corrupt)
        try:
            if pdf_path.stat().st_size < 1024:
                broken.append({"pdf": str(pdf_path), "error": "file too small (<1KB)"})
                pbar.set_postfix(broken=len(broken))
                continue
        except Exception as e:
            broken.append({"pdf": str(pdf_path), "error": f"stat failed: {type(e).__name__}: {e}"})
            pbar.set_postfix(broken=len(broken))
            continue

        pages_seen = 0
        try:
            for page_doc in iter_pdf_pages(pdf_path):
                pages_seen += 1
                if args.limit_pages and pages_seen > args.limit_pages:
                    break

                # skip empty pages
                if not page_doc.text or len(page_doc.text.strip()) < 5:
                    continue

                page_chunks = chunks_from_page(
                    doc_id=page_doc.doc_id,
                    page=page_doc.page,
                    page_text=page_doc.text,
                    max_chars=max_chars,
                    overlap_chars=overlap_chars,
                    min_chars=min_chars,
                )
                for ch in page_chunks:
                    chunks.append({
                        "doc_id": ch.doc_id,
                        "page_start": ch.page_start,
                        "page_end": ch.page_end,
                        "chunk_id": ch.chunk_id,
                        "text": ch.text,
                    })

        except Exception as e:
            broken.append({"pdf": str(pdf_path), "error": f"{type(e).__name__}: {e}"})
            pbar.set_postfix(broken=len(broken))
            continue

    if not chunks:
        raise SystemExit("No chunks produced. Are the PDFs scanned images? (This starter does not OCR.)")

    # 2) Embed in batches
    texts = [c["text"] for c in chunks]
    embeddings_all = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i:i + batch_size]
        embs = embed_texts(embedder, batch, batch_size=batch_size)
        embeddings_all.append(embs)

    import numpy as np
    embeddings = np.vstack(embeddings_all).astype("float32")

    # 3) Build FAISS index (cosine via normalized inner product)
    index = build_faiss_index(embeddings)

    manifest = {
        "pdf_dir": os.path.abspath(pdf_dir),
        "embed_model": embed_model,
        "chunk": {
            "max_chars": max_chars,
            "overlap_chars": overlap_chars,
            "min_chars": min_chars,
        },
        "batch_size": batch_size,
        "num_chunks": len(chunks),
        "dim": int(embeddings.shape[1]),
        "num_pdfs_total": len(pdfs),
        "num_broken_pdfs": len(broken),
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # write broken pdf log (if any)
    if broken:
        log_path = out_dir / "broken_pdfs.txt"
        with open(log_path, "w", encoding="utf-8") as f:
            for item in broken:
                f.write(f"{item['pdf']}\t{item['error']}\n")

    save_index(str(out_dir), index, chunks, manifest)

    print(f"Saved index to: {out_dir}")
    print(f"Chunks: {len(chunks)} | Dim: {embeddings.shape[1]}")
    print(f"Broken PDFs skipped: {len(broken)} / {len(pdfs)}")
    if broken:
        print(f"Broken PDF list written to: {out_dir / 'broken_pdfs.txt'}")


if __name__ == "__main__":
    main()
