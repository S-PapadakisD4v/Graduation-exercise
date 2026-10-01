def rank_documents(chunk_results: list[dict]) -> list[dict]:
    """Keep each document's highest-ranked chunk as its evidence."""
    documents = []
    seen = set()
    for result in chunk_results:
        document_id = result["document_id"]
        if document_id not in seen:
            seen.add(document_id)
            documents.append({**result, "rank": len(documents) + 1})
    return documents


def evaluate_ranking(ranked_document_ids: list[str], relevant_document_ids: list[str]) -> dict:
    if not relevant_document_ids or len(set(relevant_document_ids)) != len(relevant_document_ids):
        raise ValueError("Evaluation requires non-empty, unique relevance labels.")
    if len(set(ranked_document_ids)) != len(ranked_document_ids):
        raise ValueError("Evaluation rankings must contain distinct documents.")
    relevant = set(relevant_document_ids)
    first = next((rank for rank, document_id in enumerate(ranked_document_ids, 1)
                  if document_id in relevant), None)
    return {
        "accuracy_at_1": float(bool(set(ranked_document_ids[:1]) & relevant)),
        "hit_rate_at_3": float(bool(set(ranked_document_ids[:3]) & relevant)),
        "recall_at_3": len(set(ranked_document_ids[:3]) & relevant) / len(relevant),
        "recall_at_5": len(set(ranked_document_ids[:5]) & relevant) / len(relevant),
        "reciprocal_rank": 0.0 if first is None else 1.0 / first,
    }
