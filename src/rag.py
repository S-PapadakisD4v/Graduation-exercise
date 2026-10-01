import json
from time import perf_counter

from src.evaluation import evaluate_ranking, rank_documents
from src.preprocessing import clean_text
from src.retrieval import retrieve


class RagQuestionError(RuntimeError):
    def __init__(self, message: str, partial_result: dict):
        super().__init__(message)
        self.partial_result = partial_result


def build_context(results: list[dict]) -> str:
    if not results:
        raise ValueError("Retrieval returned no chunks; cannot build context.")
    passages = []
    for result in results:
        if not isinstance(result.get("text"), str) or not result["text"].strip():
            raise ValueError("Retrieved chunk has empty text.")
        passages.append(f"[{result['chunk_id']}] {result['text']}")
    return "\n\n".join(passages)


def validate_rag_item(item: dict, document_ids: set[str]) -> None:
    if not isinstance(item, dict):
        raise ValueError("Evaluation item must be a JSON object.")
    for key in ("id", "query", "reference_answer"):
        if not isinstance(item.get(key), str) or not item[key].strip():
            raise ValueError(f"Evaluation item needs a non-empty {key}.")
    labels = item.get("relevant_document_ids")
    if (not isinstance(labels, list) or not labels
            or any(not isinstance(label, str) or label not in document_ids for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Invalid relevant_document_ids in RAG evaluation item.")


def run_rag_question(question: str, embedder, store, generator, top_k: int, item=None, evaluator=None) -> dict:
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("RAG Top-K must be a positive integer.")
    question = clean_text(question)
    start = perf_counter()
    # Full ranking supports the existing document-level evaluation without extra encoding.
    retrieval_k = store.index.ntotal if item is not None else top_k
    ranking, timings = retrieve(question, embedder, store, retrieval_k)
    selected = ranking[:top_k]
    context = build_context(selected)
    context_seconds = perf_counter() - start - sum(timings.values())
    result = {
        "question": question, "retrieved_chunk_ids": json.dumps([r["chunk_id"] for r in selected]),
        "retrieved_chunks": json.dumps(selected, ensure_ascii=False),
        "retrieval_scores": json.dumps([r["score"] for r in selected]),
        "retrieved_context": context, "actual_top_k": len(selected),
        **timings, "context_seconds": max(context_seconds, 0.0),
    }
    if item is not None:
        documents = rank_documents(ranking)
        result.update(evaluate_ranking([r["document_id"] for r in documents], item["relevant_document_ids"]))
        context_ids = {r["document_id"] for r in selected}
        relevant = set(item["relevant_document_ids"])
        result["context_document_recall"] = len(context_ids & relevant) / len(relevant)
    retrieval_stage = perf_counter() - start
    try:
        generated = generator.generate(question, context)
    except (OSError, ValueError, RuntimeError) as error:
        result.update(retrieval_stage_seconds=retrieval_stage, total_rag_seconds=perf_counter() - start)
        raise RagQuestionError(str(error), result) from error
    result.update(generated)
    result["retrieval_stage_seconds"] = retrieval_stage
    result["total_rag_seconds"] = perf_counter() - start
    if item is not None:
        try:
            result.update(evaluator.score(item["reference_answer"], result["generated_answer"]))
        except (LookupError, ValueError, RuntimeError) as error:
            raise RagQuestionError(str(error), result) from error
    return result
