import re
import unicodedata


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk_documents(documents: list[dict], size: int, overlap: int) -> list[dict]:
    if type(size) is not int or size <= 0:
        raise ValueError("Chunk size must be a positive integer.")
    if type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError("Chunk overlap must satisfy 0 <= overlap < size.")
    chunks = []
    for document in documents:
        words = clean_text(document["text"]).split()
        if not words:
            raise ValueError(f"Document {document['id']} is empty after preprocessing.")
        start = 0
        number = 0
        while start < len(words):
            end = min(start + size, len(words))
            chunks.append({
                "chunk_id": f"{document['id']}::{number:03d}",
                "document_id": document["id"],
                "title": document["title"],
                "start_word": start,
                "end_word": end,
                "text": " ".join(words[start:end]),
            })
            if end == len(words):
                break
            start += size - overlap
            number += 1
    if not chunks:
        raise ValueError("No chunks were produced.")
    return chunks
