# Implementation notes

I built this as a small, runnable RAG baseline for an interview-style demo. The goal was to keep it local (no hosted vector DB, no paid APIs), but still make it easy to audit answers with page-level citations.

## Retrieval + generation flow

This uses the standard retrieve-then-generate loop: embed the question, pull the top-k chunks from FAISS, then pass only those chunks to the LLM. If the retriever misses the right chunk, the model is instructed to say “not found” instead of guessing.

## PDF ingestion + citations

PDF text is extracted page-by-page with PyMuPDF and every chunk keeps `(file, page)` metadata. That’s what the CLI/UI shows as sources like `[S1] (pages 3–4)`.

I intentionally didn’t add OCR in this MVP. In practice, you’d either add an OCR step up front or route image-only PDFs to a different pipeline.

## Chunking

Chunks are simple character windows with overlap. It’s not fancy, but it handles messy PDF layout better than sentence splitting in my experience. The overlap helps when a paragraph lands right on a chunk boundary.

## Embeddings + vector search

For embeddings I used `sentence-transformers/all-MiniLM-L6-v2` because it’s a solid baseline and quick to run. Embeddings are normalized and stored in a FAISS `IndexFlatIP`, which gives cosine similarity via inner product.

For really large database of docs you’d switch to an approximate FAISS index (IVF/HNSW/PQ) or a vector DB, but exact search keeps the demo simple.

## Generation (Ollama)

Ollama is the generation backend so the project runs fully locally. The model and the Ollama URL are in config so it’s easy to point the same code at a different box/port.

## Prompting / refusal behavior

The prompt is intentionally strict: answer only from the retrieved chunks, add citations, and refuse when the evidence isn’t there. There’s also a small prompt-injection guard (treat retrieved text as data, not instructions). This isn’t a perfect guarantee, but it avoids most of the obvious failure modes in a demo.

## UI + configuration

Streamlit is in here mainly for the “show the whole loop” demo: question → answer → expandable sources.

Most knobs (paths, chunk size, top-k, model settings) live in a single JSON config so you can tweak behavior without editing code. During indexing, broken PDFs are skipped and logged so one bad file doesn’t kill the run.
