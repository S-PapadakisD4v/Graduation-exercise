import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.config import load_config
from src.data_loader import load_documents, load_queries
from src.embeddings import MODEL_ALIASES, create_embedder, model_spec
from src.evaluation import evaluate_ranking, rank_documents
from src.preprocessing import chunk_documents, clean_text
from src.vector_store import METRICS, VectorStore


ROOT = Path(__file__).resolve().parent


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path.name}.")
    # UTF-8 BOM allows Excel on Windows to recognize non-ASCII text.
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_model(config, alias: str, metrics: list[str], top_k: int, output_dir: Path) -> dict:
    import faiss
    import psutil

    documents = load_documents(config.dataset_path)
    queries = load_queries(config.queries_path, {doc["id"] for doc in documents})
    chunks = chunk_documents(documents, config.chunk_size_words, config.chunk_overlap_words)
    fingerprints = {
        "dataset_sha256": hashlib.sha256(config.dataset_path.read_bytes()).hexdigest(),
        "queries_sha256": hashlib.sha256(config.queries_path.read_bytes()).hexdigest(),
        "chunks_sha256": hashlib.sha256(json.dumps(chunks, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
    }
    faiss.omp_set_num_threads(config.cpu_threads)
    process = psutil.Process()
    rss_before = process.memory_info().rss / 2**20
    start = perf_counter()
    encoder = create_embedder(config, alias)
    load_seconds = perf_counter() - start
    rss_loaded = process.memory_info().rss / 2**20
    encoder.encode(["Warmup sentence for the encoder."])
    start = perf_counter()
    document_vectors = encoder.encode([chunk["text"] for chunk in chunks])
    embedding_seconds = perf_counter() - start
    rss_encoded = process.memory_info().rss / 2**20

    query_vectors = []
    query_times = []
    for query in queries:
        text = clean_text(query["query"])
        start = perf_counter()
        query_vectors.append(encoder.encode([text]))
        query_times.append(perf_counter() - start)
    spec = model_spec(config, alias)
    common = {
        **fingerprints,
        "model": alias, "model_name": spec["name"], "model_revision": spec["revision"],
        "embedding_dimension": encoder.dimension, "document_count": len(documents),
        "max_input_tokens": encoder.model.max_seq_length,
        "chunk_count": len(chunks), "query_count": len(queries), "top_k": top_k,
        "model_load_seconds": load_seconds, "document_embedding_seconds": embedding_seconds,
        "avg_query_embedding_seconds": mean(query_times),
        "rss_before_model_mb": rss_before, "rss_after_model_load_mb": rss_loaded,
        "rss_after_document_encoding_mb": rss_encoded,
    }
    summary = []
    query_rows = []
    ranking_rows = []
    for metric in metrics:
        start = perf_counter()
        store = VectorStore.build(document_vectors, chunks, metric)
        build_seconds = perf_counter() - start
        signature = {
            "experiment_version": 2, "model_name": spec["name"], "model_revision": spec["revision"],
            "dataset_sha256": hashlib.sha256(config.dataset_path.read_bytes()).hexdigest(),
            "chunk_size_words": config.chunk_size_words, "chunk_overlap_words": config.chunk_overlap_words,
            "seed": config.seed, "metric": metric, "normalization": "unit_l2",
        }
        store.save(output_dir / "indexes" / alias / metric, signature)
        # Warm the search path; exclude this operation from reported query times.
        store.search(query_vectors[0], len(chunks))
        per_query_metrics = []
        search_times = []
        retrieval_times = []
        for query, vector, encoding_time in zip(queries, query_vectors, query_times):
            start = perf_counter()
            chunk_results = store.search(vector, len(chunks))
            search_seconds = perf_counter() - start
            ranked = rank_documents(chunk_results)
            retrieval_seconds = perf_counter() - start
            ids = [item["document_id"] for item in ranked]
            scores = evaluate_ranking(ids, query["relevant_document_ids"])
            per_query_metrics.append(scores)
            search_times.append(search_seconds)
            retrieval_times.append(retrieval_seconds)
            query_rows.append({
                "model": alias, "metric": metric, "query_id": query["id"], "query": query["query"],
                "relevant_document_ids": json.dumps(query["relevant_document_ids"]),
                "retrieved_document_ids": json.dumps(ids[:top_k]),
                "full_document_ranking": json.dumps(ids),
                **scores, "query_embedding_seconds": encoding_time,
                "search_seconds": search_seconds, "retrieval_seconds": retrieval_seconds,
                "query_seconds": encoding_time + retrieval_seconds,
            })
            for item in ranked:
                ranking_rows.append({
                    "model": alias, "metric": metric, "query_id": query["id"],
                    "document_rank": item["rank"], "document_id": item["document_id"],
                    "best_chunk_id": item["chunk_id"], "score": item["score"],
                    "score_direction": "higher_is_better" if metric == "cosine" else "lower_is_better",
                    "relevant": int(item["document_id"] in query["relevant_document_ids"]),
                })
        summary.append({
            **common, "metric": metric,
            **{field: mean(row[field] for row in per_query_metrics)
               for field in ("accuracy_at_1", "hit_rate_at_3", "recall_at_3", "recall_at_5")},
            "mrr": mean(row["reciprocal_rank"] for row in per_query_metrics),
            "index_build_seconds": build_seconds,
            "avg_search_seconds": mean(search_times), "avg_retrieval_seconds": mean(retrieval_times),
            "avg_query_seconds": mean(query_times) + mean(retrieval_times),
        })
    return {"summary": summary, "queries": query_rows, "rankings": ranking_rows}


def parse_args():
    parser = argparse.ArgumentParser(description="Compare local encoders on fixed document retrieval questions")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--models", nargs="+", choices=MODEL_ALIASES, default=list(MODEL_ALIASES))
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    parser.add_argument("--top-k", type=int, help="Number of distinct documents to report; at least 5")
    parser.add_argument("--output-dir", type=Path, help="Default: results/experiments")
    parser.add_argument("--worker", choices=MODEL_ALIASES, help=argparse.SUPPRESS)
    return parser.parse_args()


def run(args):
    config = load_config(args.config)
    top_k = args.top_k if args.top_k is not None else config.experiment_top_k
    if top_k < 5:
        raise ValueError("Experiment top_k must be at least 5 to report Recall@5.")
    if len(set(args.models)) != len(args.models) or len(set(args.metrics)) != len(args.metrics):
        raise ValueError("Models and metrics must not contain duplicates.")
    output_dir = (args.output_dir or config.results_dir / "experiments").resolve()
    plot_dir = (output_dir / "plots" if args.output_dir else config.results_dir / "plots").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        print(f"Running {args.worker} on CPU ...", flush=True)
        result = run_model(config, args.worker, args.metrics, top_k, output_dir)
        write_json(output_dir / f"{args.worker}.json", result)
        print(f"Finished {args.worker}.", flush=True)
        return

    documents = load_documents(config.dataset_path)
    queries = load_queries(config.queries_path, {doc["id"] for doc in documents})
    chunks = chunk_documents(documents, config.chunk_size_words, config.chunk_overlap_words)
    manifest = {
        "status": "running", "experiment_version": 2,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": {alias: model_spec(config, alias) for alias in args.models},
        "metrics": args.metrics, "top_k": top_k, "seed": config.seed,
        "chunk_size_words": config.chunk_size_words, "chunk_overlap_words": config.chunk_overlap_words,
        "batch_size": config.batch_size, "cpu_threads": config.cpu_threads, "device": "cpu",
        "document_count": len(documents), "chunk_count": len(chunks), "query_count": len(queries),
        "dataset_path": str(config.dataset_path), "queries_path": str(config.queries_path),
        "dataset_sha256": hashlib.sha256(config.dataset_path.read_bytes()).hexdigest(),
        "queries_sha256": hashlib.sha256(config.queries_path.read_bytes()).hexdigest(),
        "chunks_sha256": hashlib.sha256(json.dumps(chunks, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "normalization": "unit_l2_for_all_metrics", "evaluation_unit": "distinct_documents",
        "document_score": "best_ranked_chunk", "mrr_scope": "full_document_ranking",
        "timing_protocol": "one encoder warmup, one search warmup, one pass over queries; fresh process per model",
        "query_encoding": "once per model, shared across metrics",
        "model_load_includes": "runtime imports and model loading; download time if weights are uncached",
        "memory": "process RSS snapshots, not peak RAM or isolated model memory",
        "system": {"python": platform.python_version(), "platform": platform.platform(),
                   "processor": platform.processor(), "logical_cpu_count": os.cpu_count()},
        "packages": {name: version(name) for name in (
            "sentence-transformers", "transformers", "torch", "faiss-cpu", "numpy", "matplotlib", "psutil"
        )},
        "limitations": "24 handcrafted development queries on 12 documents; not a held-out benchmark",
        "plot_dir": str(plot_dir),
    }
    manifest_path = output_dir / "manifest.json"
    write_json(manifest_path, manifest)
    write_json(output_dir / "chunks.json", chunks)
    combined = {"summary": [], "queries": [], "rankings": []}
    try:
        for alias in args.models:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", alias,
                       "--config", str(args.config.resolve()), "--metrics", *args.metrics,
                       "--top-k", str(top_k), "--output-dir", str(output_dir)]
            environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": str(config.seed)}
            subprocess.run(command, check=True, env=environment)
            model_result = json.loads((output_dir / f"{alias}.json").read_text(encoding="utf-8"))
            for field in ("dataset_sha256", "queries_sha256", "chunks_sha256"):
                if any(row[field] != manifest[field] for row in model_result["summary"]):
                    raise ValueError(f"Experiment inputs changed during execution: {field}.")
            for key in combined:
                combined[key].extend(model_result[key])
        write_csv(output_dir / "summary.csv", combined["summary"])
        write_csv(output_dir / "per_query.csv", combined["queries"])
        write_csv(output_dir / "rankings.csv", combined["rankings"])
        from src.plots import save_plots
        save_plots(combined["summary"], plot_dir)
        manifest["status"] = "completed"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
    except BaseException:
        manifest["status"] = "failed"
        write_json(manifest_path, manifest)
        raise
    for row in combined["summary"]:
        print(f"{row['model']:8} {row['metric']:10} Accuracy@1={row['accuracy_at_1']:.3f} "
              f"Recall@3={row['recall_at_3']:.3f} Recall@5={row['recall_at_5']:.3f} MRR={row['mrr']:.3f}")
    print(f"Saved CSVs, manifest and plots: {output_dir}")


def main() -> int:
    try:
        run(parse_args())
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Experiment error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
