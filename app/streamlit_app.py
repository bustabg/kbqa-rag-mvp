import os
import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
import streamlit as st
from src.pipeline import RAGPipeline
from src.config import load_config, cfg_get, default_config_path

st.set_page_config(page_title="KB-aware Q&A", layout="wide")
st.title("KB-aware Q&A over PDFs (FAISS + Ollama)")
st.caption("Answers are grounded in retrieved PDF chunks and should include citations like [S1].")

@st.cache_resource(show_spinner=False)
def get_pipeline(index_dir: str, config_path: str | None, _config_mtime: float):
    cfg = load_config(config_path)

    # Backwards compatible: support both the old flat keys and the new nested schema
    embed_model = cfg_get(cfg, "embedding.model", cfg.get("embed_model", "sentence-transformers/all-MiniLM-L6-v2"))
    top_k = int(cfg_get(cfg, "retrieval.top_k", int(cfg.get("retrieval", {}).get("top_k", 6))))

    ollama_model = cfg_get(cfg, "generation.model", cfg.get("ollama_model", "llama3.1:8b"))
    ollama_base_url = cfg_get(cfg, "generation.base_url", cfg.get("ollama_base_url", "http://localhost:11434"))
    temperature = float(cfg_get(cfg, "generation.temperature", 0.2))
    num_predict = cfg_get(cfg, "generation.num_predict", None)
    timeout_sec = int(cfg_get(cfg, "generation.timeout_sec", 300))

    return RAGPipeline(
        index_dir=index_dir,
        embed_model=embed_model,
        ollama_model=ollama_model,
        ollama_base_url=ollama_base_url,
        top_k=top_k,
        temperature=temperature,
        num_predict=num_predict,
        timeout_sec=timeout_sec,
    )

with st.sidebar:
    st.header("Settings")
    resolved_config_path = str(default_config_path())
    cfg_sidebar = load_config(None)
    default_index_dir = cfg_get(cfg_sidebar, "paths.index_dir", "index")
    index_dir = st.text_input("Index directory", value=str(default_index_dir))
    st.text_input("Config JSON", value=resolved_config_path, disabled=True)
    question = st.text_area("Question", height=120, placeholder="Ask a question about the PDFs...")
    ask = st.button("Ask")

if ask and question.strip():
    with st.spinner("Loading pipeline (first time only) ..."):
        try:
            config_mtime = os.path.getmtime(resolved_config_path) if os.path.exists(resolved_config_path) else 0.0
            pipe = get_pipeline(index_dir.strip(), resolved_config_path, config_mtime)
        except Exception as e:
            st.error(f"Error loading pipeline: {e}")
            st.stop()

    with st.spinner("Retrieving and answering..."):
        try:
            result = pipe.ask(question.strip())
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    st.subheader("Answer")
    st.write(result["answer"] if result["answer"] else "(No response)")

    st.subheader("Retrieved sources")
    for i, s in enumerate(result["sources"], start=1):
        title = f"S{i}: {s['doc_id']} (pages {s['page_start']}-{s['page_end']}) score={s['score']:.3f}"
        with st.expander(title):
            st.write(s["snippet"])
else:
    st.info("Build the index first (scripts/build_index.py), then ask a question.")
