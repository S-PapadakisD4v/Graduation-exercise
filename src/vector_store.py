import hashlib
import json
from pathlib import Path

import faiss
import numpy as np


METRICS = ("cosine", "euclidean", "manhattan")
FAISS_METRICS = {"cosine": faiss.METRIC_INNER_PRODUCT,
                 "euclidean": faiss.METRIC_L2, "manhattan": faiss.METRIC_L1}


def normalized_vectors(vectors: np.ndarray) -> np.ndarray:
    vectors = np.array(vectors, dtype=np.float32, order="C", copy=True)
    if vectors.ndim != 2 or not all(vectors.shape):
        raise ValueError("Vectors must be a non-empty two-dimensional matrix.")
    if not np.isfinite(vectors).all():
        raise ValueError("Vectors contain NaN or infinity.")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Vectors must have finite, non-zero norms.")
    faiss.normalize_L2(vectors)
    return vectors


class VectorStore:
    def __init__(self, index, chunks: list[dict], metric: str = "cosine"):
        if metric not in METRICS:
            raise ValueError(f"Metric must be one of {METRICS}.")
        if (not isinstance(index, faiss.IndexFlat) or index.metric_type != FAISS_METRICS[metric]
                or index.ntotal != len(chunks) or not chunks):
            raise ValueError("Expected a non-empty flat index matching the metric and chunk count.")
        self.index = index
        self.chunks = chunks
        self.metric = metric

    @classmethod
    def build(cls, vectors: np.ndarray, chunks: list[dict], metric: str = "cosine"):
        if metric not in METRICS:
            raise ValueError(f"Metric must be one of {METRICS}.")
        vectors = normalized_vectors(vectors)
        if len(vectors) != len(chunks):
            raise ValueError("Each chunk must have exactly one embedding.")
        if metric == "cosine":
            index = faiss.IndexFlatIP(vectors.shape[1])
        elif metric == "euclidean":
            index = faiss.IndexFlatL2(vectors.shape[1])
        else:
            index = faiss.IndexFlat(vectors.shape[1], faiss.METRIC_L1)
        index.add(vectors)
        return cls(index, chunks, metric)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[dict]:
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        query_vector = normalized_vectors(query_vector)
        if query_vector.shape != (1, self.index.d):
            raise ValueError(f"Expected one query vector with dimension {self.index.d}.")
        scores, positions = self.index.search(query_vector, min(top_k, self.index.ntotal))
        # FAISS reports squared L2; expose actual Euclidean distance to the user.
        if self.metric == "euclidean":
            scores = np.sqrt(np.maximum(scores, 0))
        results = []
        for rank, (score, position) in enumerate(zip(scores[0], positions[0]), start=1):
            item = {"rank": rank, "metric": self.metric, "score": float(score),
                    **self.chunks[int(position)]}
            if self.metric == "cosine":
                item["cosine_similarity"] = float(score)
            results.append(item)
        return results

    def save(self, directory: Path, signature: dict) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        # Byte serialization also supports Windows paths containing Greek characters.
        index_bytes = faiss.serialize_index(self.index).tobytes()
        metadata = {
            "signature": signature, "dimension": self.index.d,
            "metric": self.metric,
            "index_sha256": hashlib.sha256(index_bytes).hexdigest(), "chunks": self.chunks,
        }
        (directory / "index.faiss").write_bytes(index_bytes)
        (directory / "chunks.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path, signature: dict, chunks: list[dict], metric: str = "cosine"):
        try:
            metadata = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
            if metadata["signature"] != signature or metadata["chunks"] != chunks:
                raise ValueError("Dataset, chunks, config or dependencies changed.")
            if metadata.get("metric", "cosine") != metric:
                raise ValueError("Stored metric differs from the requested metric.")
            index_bytes = (directory / "index.faiss").read_bytes()
            if hashlib.sha256(index_bytes).hexdigest() != metadata["index_sha256"]:
                raise ValueError("Index checksum mismatch.")
            index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype=np.uint8).copy())
            if index.d != metadata["dimension"]:
                raise ValueError("Index dimension mismatch.")
            return cls(index, chunks, metric)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            raise ValueError(f"Cannot reuse saved index: {error} Run again with --rebuild.") from error
