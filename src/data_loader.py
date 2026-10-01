import json
from pathlib import Path


def load_documents(path: Path) -> list[dict]:
    documents = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(documents, list) or not documents:
        raise ValueError("Dataset must be a non-empty JSON list.")
    seen = set()
    for position, document in enumerate(documents):
        if not isinstance(document, dict):
            raise ValueError(f"Document {position} must be a JSON object.")
        for key in ("id", "title", "text"):
            if not isinstance(document.get(key), str) or not document[key].strip():
                raise ValueError(f"Document {position}: {key} must be a non-empty string.")
        if document["id"] in seen:
            raise ValueError(f"Duplicate document id: {document['id']}")
        seen.add(document["id"])
    return documents


def load_queries(path: Path, document_ids: set[str]) -> list[dict]:
    queries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(queries, list) or not queries:
        raise ValueError("Queries must be a non-empty JSON list.")
    seen = set()
    for position, query in enumerate(queries):
        if not isinstance(query, dict):
            raise ValueError(f"Query {position} must be a JSON object.")
        for key in ("id", "query"):
            if not isinstance(query.get(key), str) or not query[key].strip():
                raise ValueError(f"Query {position}: {key} must be a non-empty string.")
        if query["id"] in seen:
            raise ValueError(f"Duplicate query id: {query['id']}")
        seen.add(query["id"])
        relevant = query.get("relevant_document_ids")
        if (not isinstance(relevant, list) or not relevant
                or any(not isinstance(item, str) or item not in document_ids for item in relevant)
                or len(set(relevant)) != len(relevant)):
            raise ValueError(f"Query {query['id']} needs unique relevance labels referencing existing documents.")
    return queries
