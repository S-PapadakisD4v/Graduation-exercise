import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from src.config import load_config
from src.data_loader import load_documents
from src.preprocessing import chunk_documents, clean_text


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="CPU baseline: MiniLM -> FAISS -> cosine Top-K")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.json")
    parser.add_argument("--query", help="English question; omit for interactive input")
    parser.add_argument("--top-k", type=int, help="Positive number of chunks to retrieve")
    parser.add_argument("--rebuild", action="store_true", help="Recreate and save document embeddings/index")
    parser.add_argument("--model", choices=("sbert", "mpnet", "roberta"), help="Embedding model alias")
    parser.add_argument("--metric", choices=("cosine", "euclidean", "manhattan"), help="Retrieval metric")
    return parser.parse_args()


def run(args) -> None:
    start_total = perf_counter()
    config = load_config(args.config)
    top_k = config.top_k if args.top_k is None else args.top_k
    if top_k <= 0:
        raise ValueError("--top-k must be a positive integer.")
    query = clean_text(args.query if args.query is not None else input("Query (English): "))
    if not query:
        raise ValueError("Query must not be empty.")
    documents = load_documents(config.dataset_path)
    chunks = chunk_documents(documents, config.chunk_size_words, config.chunk_overlap_words)

    from src.embeddings import create_embedder, model_spec
    from src.retrieval import retrieve
    from src.vector_store import VectorStore
    import faiss

    faiss.omp_set_num_threads(config.cpu_threads)
    model = args.model or config.default_model
    metric = args.metric or config.default_metric
    spec = model_spec(config, model)
    packages = {name: version(name) for name in (
        "sentence-transformers", "transformers", "torch", "faiss-cpu", "numpy"
    )}
    signature = {
        "pipeline_version": 1,
        "dataset_sha256": hashlib.sha256(config.dataset_path.read_bytes()).hexdigest(),
        "model_name": spec["name"], "model_revision": spec["revision"],
        "chunk_size_words": config.chunk_size_words,
        "chunk_overlap_words": config.chunk_overlap_words,
        "seed": config.seed, "cpu_threads": config.cpu_threads,
        "batch_size": config.batch_size, "metric": metric, "packages": packages,
    }
    print(f"Documents: {len(documents)} | Chunks: {len(chunks)} | Device: CPU", flush=True)
    print(f"Loading {spec['name']} | metric={metric} ...", flush=True)
    start = perf_counter()
    embedder = create_embedder(config, model)
    timings = {"model_load_seconds": perf_counter() - start}
    # Preserve the original baseline index location and cache signature.
    index_dir = (config.results_dir / "index" if model == "sbert" and metric == "cosine"
                 else config.results_dir / "model_indexes" / model / metric)
    reuse = not args.rebuild and index_dir.exists()
    if reuse:
        start = perf_counter()
        store = VectorStore.load(index_dir, signature, chunks, metric)
        if store.index.d != embedder.dimension:
            raise ValueError("Model and index dimensions differ. Run with --rebuild.")
        timings["index_load_seconds"] = perf_counter() - start
        timings["document_embedding_seconds"] = None
        timings["index_build_seconds"] = None
        print("Reused saved FAISS index.")
    else:
        print("Encoding chunks and building FAISS index ...", flush=True)
        start = perf_counter()
        vectors = embedder.encode([chunk["text"] for chunk in chunks])
        timings["document_embedding_seconds"] = perf_counter() - start
        start = perf_counter()
        store = VectorStore.build(vectors, chunks, metric)
        timings["index_build_seconds"] = perf_counter() - start
        store.save(index_dir, signature)
    results, query_timings = retrieve(query, embedder, store, top_k)
    timings.update(query_timings)
    timings["total_pipeline_seconds"] = perf_counter() - start_total
    report = {
        "query": query, "requested_top_k": top_k, "returned_top_k": len(results),
        "document_count": len(documents), "chunk_count": len(chunks),
        "embedding_dimension": store.index.d, "index_reused": reuse,
        "signature": signature,
        "system": {"python": platform.python_version(), "platform": platform.platform(),
                   "device": "cpu", "cpu_threads": config.cpu_threads},
        "timings": timings, "results": results,
    }
    output_path = config.results_dir / "latest_search.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nQuery: {query}")
    for result in results:
        print(f"\n{result['rank']}. {result['title']} [{result['chunk_id']}] "
              f"{metric}={result['score']:.4f}")
        print(result["text"])
    print(f"\nQuery embedding: {timings['query_embedding_seconds']:.4f}s | "
          f"FAISS search: {timings['retrieval_seconds']:.6f}s")
    print(f"Saved report: {output_path}")


def main() -> int:
    args = parse_args()
    try:
        run(args)
    except ImportError as error:
        print(f"Missing dependency: {error}. Install requirements.txt in your venv.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, EOFError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
