import argparse
import json
import sys
from pathlib import Path

from src.config import load_config
from src.generation import LocalGenerator, load_generation_config
from src.rag import run_rag_question
from src.retrieval import prepare_retriever


def main() -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="One local RAG question using the existing FAISS retriever")
    parser.add_argument("--config", type=Path, default=root / "config.json")
    parser.add_argument("--rag-config", type=Path, default=root / "rag_config.json")
    parser.add_argument("--model", choices=("sbert", "mpnet", "roberta"))
    parser.add_argument("--metric", choices=("cosine", "euclidean", "manhattan"))
    parser.add_argument("--query")
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        rag = load_generation_config(args.rag_config)
        top_k = rag.top_k if args.top_k is None else args.top_k
        if top_k <= 0:
            raise ValueError("Top-K must be positive.")
        question = args.query if args.query is not None else input("Question (English): ")
        if not question.strip():
            raise ValueError("Question must not be empty.")
        alias = args.model or config.default_model
        metric = args.metric or config.default_metric
        print(f"Loading retriever: {alias}/{metric} ...", flush=True)
        embedder, store, setup = prepare_retriever(config, alias, metric)
        print(f"Loading local generator: {rag.model_name} ...", flush=True)
        generator = LocalGenerator(rag, config.cache_dir, config.seed, config.cpu_threads)
        result = run_rag_question(question, embedder, store, generator, top_k)
        result.update(embedding_model=alias, metric=metric, top_k=top_k, setup=setup,
                      generation_model=rag.model_name, generation_revision=rag.model_revision,
                      prompt_template=generator.prompt_template, max_new_tokens=rag.max_new_tokens,
                      do_sample=False, seed=config.seed, generation_model_load_seconds=generator.load_seconds)
        config.results_dir.mkdir(parents=True, exist_ok=True)
        output = config.results_dir / "latest_rag.json"
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nQuestion:\n{result['question']}\n\nRetrieved chunks:")
        for rank, chunk in enumerate(json.loads(result["retrieved_chunks"]), 1):
            print(f"{rank}. {chunk['chunk_id']} {metric}={chunk['score']:.4f}\n{chunk['text']}\n")
        print(f"Generated answer:\n{result['generated_answer']}")
        print(f"\nRetrieval time: {result['retrieval_stage_seconds']:.4f}s")
        print(f"Generation time: {result['generation_seconds']:.4f}s")
        print(f"Total RAG time: {result['total_rag_seconds']:.4f}s")
        print(f"Saved: {output}")
    except (ImportError, OSError, ValueError, RuntimeError, EOFError) as error:
        print(f"RAG error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
