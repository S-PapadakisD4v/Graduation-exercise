import argparse
import gc
import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from run_experiments import write_csv, write_json
from src.answer_evaluation import AnswerEvaluator
from src.config import load_config
from src.data_loader import load_documents
from src.embeddings import MODEL_ALIASES, model_spec
from src.generation import LocalGenerator, load_generation_config
from src.rag import RagQuestionError, run_rag_question, validate_rag_item
from src.retrieval import prepare_retriever
from src.vector_store import METRICS


ANSWER_FIELDS = ("bleu", "rouge_1", "rouge_l", "meteor")
RETRIEVAL_FIELDS = ("accuracy_at_1", "hit_rate_at_3", "recall_at_3", "recall_at_5",
                    "reciprocal_rank", "context_document_recall")
TIME_FIELDS = ("query_embedding_seconds", "retrieval_seconds", "context_seconds",
               "retrieval_stage_seconds", "generation_seconds", "total_rag_seconds")


def empty_row(item, alias: str, metric: str, rag, top_k: int) -> dict:
    return {
        "question_id": item.get("id", ""), "question": item.get("query", ""),
        "reference_answer": item.get("reference_answer", ""),
        "relevant_document_ids": json.dumps(item.get("relevant_document_ids", [])),
        "embedding_model": alias, "metric": metric, "top_k": top_k,
        "generation_model": rag.model_name, "generation_revision": rag.model_revision,
        "status": "error", "error": "", "retrieved_chunk_ids": "[]", "retrieved_chunks": "[]",
        "retrieval_scores": "[]", "retrieved_context": "", "generated_answer": "",
        "actual_top_k": "", "prompt_tokens": "", "output_tokens": "", "output_truncated": "",
        **{field: "" for field in (*ANSWER_FIELDS, *RETRIEVAL_FIELDS, *TIME_FIELDS)},
    }


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    combinations = list(dict.fromkeys((row["embedding_model"], row["metric"]) for row in rows))
    for alias, metric in combinations:
        group = [row for row in rows if row["embedding_model"] == alias and row["metric"] == metric]
        valid = [row for row in group if row["status"] == "ok"]
        scores = {field: mean(row[field] for row in valid) if valid else ""
                  for field in (*ANSWER_FIELDS, *RETRIEVAL_FIELDS)}
        scores["mrr"] = scores.pop("reciprocal_rank")
        summary.append({
            "embedding_model": alias, "metric": metric, "top_k": group[0]["top_k"],
            "generation_model": group[0]["generation_model"], "question_count": len(group),
            "successful_questions": len(valid), "failed_questions": len(group) - len(valid),
            **scores,
            "avg_retrieval_seconds": mean(r["retrieval_stage_seconds"] for r in valid) if valid else "",
            "avg_generation_seconds": mean(r["generation_seconds"] for r in valid) if valid else "",
            "avg_total_rag_seconds": mean(r["total_rag_seconds"] for r in valid) if valid else "",
            "truncated_answers": sum(bool(r["output_truncated"]) for r in valid),
        })
    return summary


def write_manual(rows: list[dict], output: Path) -> Path:
    path = output / "manual_evaluation.csv"
    if path.exists():
        import csv
        with path.open(encoding="utf-8-sig", newline="") as stream:
            annotated = any(any((row.get(key) or "").strip() for key in ("correctness", "relevance", "groundedness", "notes"))
                            for row in csv.DictReader(stream))
        if annotated:
            path = output / f"manual_evaluation_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}.csv"
    write_csv(path, [{
        "question_id": row["question_id"], "question": row["question"],
        "reference_answer": row["reference_answer"], "generated_answer": row["generated_answer"],
        "embedding_model": row["embedding_model"], "metric": row["metric"],
        "retrieved_context": row["retrieved_context"], "status": row["status"], "error": row["error"],
        "correctness": "", "relevance": "", "groundedness": "", "notes": "",
    } for row in rows])
    return path


def run(args) -> None:
    config = load_config(args.config)
    rag = load_generation_config(args.rag_config)
    top_k = rag.top_k if args.top_k is None else args.top_k
    if top_k <= 0:
        raise ValueError("RAG Top-K must be positive.")
    if len(set(args.models)) != len(args.models) or len(set(args.metrics)) != len(args.metrics):
        raise ValueError("Models/metrics must be unique.")
    items = json.loads(config.queries_path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("RAG queries must be a non-empty JSON list.")
    if args.question_ids:
        requested = set(args.question_ids)
        available = {item.get("id") for item in items if isinstance(item, dict)}
        if not requested <= available:
            raise ValueError(f"Unknown question IDs: {requested - available}")
        items = [item for item in items if isinstance(item, dict) and item.get("id") in requested]
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive.")
        items = items[:args.limit]
    documents = load_documents(config.dataset_path)
    document_ids = {doc["id"] for doc in documents}
    output = (args.output_dir or config.results_dir / "rag_experiments").resolve()
    output.mkdir(parents=True, exist_ok=True)
    plot_dir = output / "plots" if args.output_dir else config.results_dir / "plots"
    manifest = {
        "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_models": {alias: model_spec(config, alias) for alias in args.models},
        "metrics": args.metrics, "top_k_chunks": top_k,
        "dataset_sha256": hashlib.sha256(config.dataset_path.read_bytes()).hexdigest(),
        "queries_sha256": hashlib.sha256(config.queries_path.read_bytes()).hexdigest(),
        "question_ids": [item.get("id", "") if isinstance(item, dict) else "invalid" for item in items],
        "generation": {"model_name": rag.model_name, "revision": rag.model_revision,
                       "dtype": "float32", "device": "cpu", "do_sample": False, "num_beams": 1,
                       "temperature": None, "max_new_tokens": rag.max_new_tokens,
                       "max_input_tokens": rag.max_input_tokens},
        "seed": config.seed, "cpu_threads": config.cpu_threads, "batch_size": config.batch_size,
        "chunk_size_words": config.chunk_size_words, "chunk_overlap_words": config.chunk_overlap_words,
        "evaluation": {"bleu": "sentence BLEU-4, Treebank lowercase tokens, method1 smoothing",
                       "rouge": "ROUGE-1/L F1, Porter stemming", "meteor": "NLTK METEOR, stemming and WordNet synonyms",
                       "retrieval": "full distinct-document ranking, best chunk per document",
                       "context": "exact first K chunks; repeated documents retained",
                       "aggregate": "successful questions only; failure counts reported",
                       "caution": "lexical scores are not absolute correctness or grounding measures"},
        "system": {"python": platform.python_version(), "platform": platform.platform()},
        "packages": {name: version(name) for name in (
            "torch", "transformers", "sentence-transformers", "faiss-cpu", "numpy", "nltk", "rouge-score", "matplotlib"
        )},
        "retriever_setups": {}, "plot_dir": str(plot_dir),
    }
    manifest_path = output / "manifest.json"
    write_json(manifest_path, manifest)
    rows = []
    try:
        evaluator = AnswerEvaluator(config.cache_dir.parent / "nltk_data")
        print(f"Loading one shared generator: {rag.model_name} ...", flush=True)
        generator = LocalGenerator(rag, config.cache_dir, config.seed, config.cpu_threads)
        manifest.update(generation_model_load_seconds=generator.load_seconds,
                        prompt_template=generator.prompt_template,
                        prompt_sha256=hashlib.sha256(generator.prompt_template.encode()).hexdigest(),
                        chat_template=generator.tokenizer.chat_template,
                        wordnet_version=evaluator.wordnet.get_version())
        wordnet_archive = config.cache_dir.parent / "nltk_data" / "corpora" / "wordnet.zip"
        if wordnet_archive.exists():
            manifest["wordnet_sha256"] = hashlib.sha256(wordnet_archive.read_bytes()).hexdigest()
        counts = Counter(item.get("id") for item in items if isinstance(item, dict) and isinstance(item.get("id"), str))
        for alias in args.models:
            encoder = None
            vectors = None
            for metric in args.metrics:
                try:
                    encoder, store, setup = prepare_retriever(config, alias, metric, encoder, vectors)
                    vectors = store.index.reconstruct_n(0, store.index.ntotal)
                    manifest["retriever_setups"][f"{alias}/{metric}"] = setup
                    setup_error = None
                except (OSError, ValueError, RuntimeError) as error:
                    setup_error = str(error)
                for position, raw_item in enumerate(items):
                    item = raw_item if isinstance(raw_item, dict) else {"id": f"invalid_{position}"}
                    row = empty_row(item, alias, metric, rag, top_k)
                    print(f"RAG {alias}/{metric}: {row['question_id']}", flush=True)
                    try:
                        if setup_error:
                            raise RuntimeError(setup_error)
                        validate_rag_item(item, document_ids)
                        if counts[item["id"]] != 1:
                            raise ValueError("Duplicate evaluation question ID.")
                        row.update(run_rag_question(item["query"], encoder, store, generator,
                                                    top_k, item, evaluator))
                        row["status"] = "ok"
                    except RagQuestionError as error:
                        row.update(error.partial_result)
                        row["error"] = str(error)
                    except (OSError, ValueError, RuntimeError) as error:
                        row["error"] = str(error)
                    rows.append(row)
                    write_csv(output / "per_question.csv", rows)
            encoder = None
            vectors = None
            store = None
            gc.collect()
        if hashlib.sha256(config.dataset_path.read_bytes()).hexdigest() != manifest["dataset_sha256"]:
            raise ValueError("Dataset changed during the experiment.")
        if hashlib.sha256(config.queries_path.read_bytes()).hexdigest() != manifest["queries_sha256"]:
            raise ValueError("Queries/references changed during the experiment.")
        summary = summarize(rows)
        write_csv(output / "summary.csv", summary)
        manifest["manual_evaluation_path"] = str(write_manual(rows, output))
        from src.rag_plots import save_rag_plots
        save_rag_plots(summary, plot_dir)
        manifest["retrieval_vs_quality_plot"] = "created" if len({r["context_document_recall"] for r in summary if r["successful_questions"]}) > 1 else "omitted: identical context document recall across combinations"
        failures = sum(row["status"] != "ok" for row in rows)
        manifest.update(status="completed_with_errors" if failures else "completed",
                        failed_questions=failures, total_questions=len(rows),
                        completed_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(manifest_path, manifest)
        print(f"Saved {len(rows)} RAG rows ({failures} errors): {output}")
    except BaseException:
        manifest["status"] = "failed"
        write_json(manifest_path, manifest)
        raise


def main() -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compare embeddings using one fixed local RAG generator")
    parser.add_argument("--config", type=Path, default=root / "config.json")
    parser.add_argument("--rag-config", type=Path, default=root / "rag_config.json")
    parser.add_argument("--models", nargs="+", choices=MODEL_ALIASES, default=list(MODEL_ALIASES))
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--limit", type=int, help="First N questions, identically for every model")
    parser.add_argument("--question-ids", nargs="+", help="Fixed subset IDs for every model")
    parser.add_argument("--output-dir", type=Path)
    try:
        run(parser.parse_args())
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"RAG experiment error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
