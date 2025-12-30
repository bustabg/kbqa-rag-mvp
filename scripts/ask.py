from __future__ import annotations
import argparse
from src.qa import answer_question
from src.config import load_config, cfg_get

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", help="Question to ask")
    ap.add_argument("--config", default=None, help="Path to config JSON (optional; defaults to config.json)")
    ap.add_argument("--index_dir", default=None, help="Index directory (overrides config.paths.index_dir)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    index_dir = args.index_dir or cfg_get(cfg, "paths.index_dir", "index")

    out = answer_question(args.question, index_dir=str(index_dir), config_path=args.config)
    print("\nANSWER:\n")
    print(out["answer"])
    print("\nSOURCES:\n")
    for s in out["sources"]:
        print(f'- {s["doc_id"]} pages {s["page_start"]}-{s["page_end"]} score={s["score"]:.4f}')
        snip = (s.get("snippet") or "")[:200].replace("\n", " ")
        print(f"  {snip}...")
    print()

if __name__ == "__main__":
    main()
