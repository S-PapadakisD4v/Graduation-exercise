import argparse
import sys
from pathlib import Path

from src.config import load_config
from src.generation import load_generation_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pinned local RAG weights and WordNet once")
    root = Path(__file__).resolve().parent
    parser.add_argument("--config", type=Path, default=root / "config.json")
    parser.add_argument("--rag-config", type=Path, default=root / "rag_config.json")
    args = parser.parse_args()
    try:
        import nltk
        from huggingface_hub import snapshot_download

        config = load_config(args.config)
        rag = load_generation_config(args.rag_config)
        snapshot_download(
            rag.model_name, revision=rag.model_revision, cache_dir=str(config.cache_dir),
            allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "*.jinja"],
            max_workers=1,
        )
        nltk.download("wordnet", download_dir=str(config.cache_dir.parent / "nltk_data"), raise_on_error=True)
        print("Local generation weights and WordNet are ready.")
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"Resource setup error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
