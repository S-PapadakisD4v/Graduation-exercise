import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    dataset_path: Path
    results_dir: Path
    cache_dir: Path
    model_name: str
    model_revision: str
    chunk_size_words: int
    chunk_overlap_words: int
    batch_size: int
    top_k: int
    seed: int
    cpu_threads: int
    queries_path: Path = Path("data/queries.json")
    default_model: str = "sbert"
    default_metric: str = "cosine"
    experiment_top_k: int = 5


def load_config(path: Path) -> Config:
    path = path.resolve()
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Config must be a JSON object.")
    optional = {"queries_path", "default_model", "default_metric", "experiment_top_k"}
    required = set(Config.__dataclass_fields__) - optional
    if not required <= set(values) or set(values) - required - optional:
        raise ValueError(f"Required config keys: {', '.join(sorted(required))}. Optional: {', '.join(sorted(optional))}.")
    values.setdefault("queries_path", "data/queries.json")
    values.setdefault("default_model", "sbert")
    values.setdefault("default_metric", "cosine")
    values.setdefault("experiment_top_k", 5)
    for key in ("chunk_size_words", "batch_size", "top_k", "cpu_threads", "experiment_top_k"):
        if type(values[key]) is not int or values[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("seed", "chunk_overlap_words"):
        if type(values[key]) is not int or values[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer.")
    if values["seed"] >= 2**32:
        raise ValueError("seed must be smaller than 2**32.")
    if values["chunk_overlap_words"] >= values["chunk_size_words"]:
        raise ValueError("chunk_overlap_words must be smaller than chunk_size_words.")
    for key in ("model_name", "model_revision", "dataset_path", "results_dir", "cache_dir", "queries_path"):
        if not isinstance(values[key], str) or not values[key].strip():
            raise ValueError(f"{key} must be a non-empty string.")
    if values["default_model"] not in ("sbert", "mpnet", "roberta"):
        raise ValueError("default_model must be sbert, mpnet or roberta. USE is deferred.")
    if values["default_metric"] not in ("cosine", "euclidean", "manhattan"):
        raise ValueError("default_metric must be cosine, euclidean or manhattan.")
    for key in ("dataset_path", "results_dir", "cache_dir", "queries_path"):
        values[key] = (path.parent / values[key]).resolve()
    return Config(**values)
