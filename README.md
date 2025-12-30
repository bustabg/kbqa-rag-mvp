# KB-aware Q&A over PDFs (FAISS + Ollama)

A small RAG demo: index a folder of PDFs into a local FAISS index, then answer questions with a local Ollama model. Answers include inline citations like **[S1]** so you can see where each claim came from.

## What’s in this repo

- `scripts/build_index.py` — reads PDFs, chunks them, embeds them, writes `index/`
- `scripts/ask.py` — quick CLI to query an existing index
- `app/streamlit_app.py` — Streamlit UI (answer + expandable sources)

## Quick start

### 1) Prereqs

- Python **3.10+**
- **Ollama** installed and running
- CUDA GPU is strongly recommended (the current default assumes CUDA is available)

### 2) Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### 3) Configure

Config is loaded in this order:

1) `$KBQA_CONFIG` (if set)
2) `./config.json` (if present)
3) `./config.example.json`

Make a local config you can edit:

```bash
cp config.example.json config.json
```

The two settings you’ll touch most often:

- `generation.base_url` (e.g. `http://127.0.0.1:11440`)
- `generation.model` (e.g. `llama3.1:8b`)

### 4) Start Ollama

If you need a non-default port:

```bash
OLLAMA_HOST=127.0.0.1:11440 ollama serve
```

Then pull your model once:

```bash
ollama pull llama3.1:8b
```

### 5) Build the index

Drop PDFs under `data/pdfs/` (or whatever you set in `paths.pdf_dir`), then:

```bash
python -m scripts.build_index
```

Outputs land in `index/` (or `paths.index_dir`):

- `faiss.index`
- `chunks.jsonl`
- `manifest.json`
- `broken_pdfs.txt` (only if something was skipped)

### 6) Ask questions

CLI:

```bash
python -m scripts.ask "What is this knowledge base about?" --index_dir index
```

UI:

```bash
streamlit run app/streamlit_app.py
```
