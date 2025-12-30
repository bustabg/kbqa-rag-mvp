from __future__ import annotations
import requests

def ollama_generate(
    prompt: str,
    model: str = "llama3.1:8b",
    base_url: str = "http://localhost:11434",
    temperature: float = 0.2,
    num_predict: int | None = None,
    timeout_sec: int = 300,
) -> str:
    """Call Ollama /api/generate (non-streaming)."""
    url = base_url.rstrip("/") + "/api/generate"
    options = {"temperature": temperature}
    if num_predict is not None:
        # Ollama uses num_predict as "max tokens" to generate.
        options["num_predict"] = int(num_predict)

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": options,
    }
    r = requests.post(url, json=payload, timeout=timeout_sec)
    r.raise_for_status()
    return (r.json().get("response") or "").strip()
