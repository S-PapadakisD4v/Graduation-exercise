import random
from pathlib import Path

import numpy as np


MODEL_SPECS = {
    "mpnet": {
        "name": "sentence-transformers/all-mpnet-base-v2",
        "revision": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    },
    "roberta": {
        "name": "sentence-transformers/all-distilroberta-v1",
        "revision": "842eaed40bee4d61673a81c92d5689a8fed7a09f",
    },
}
MODEL_ALIASES = ("sbert", "mpnet", "roberta")


def model_spec(config, alias: str) -> dict:
    if alias == "sbert":
        return {"name": config.model_name, "revision": config.model_revision}
    if alias not in MODEL_SPECS:
        raise ValueError("Model must be sbert, mpnet or roberta. USE requires a separate TensorFlow runtime and is deferred.")
    return MODEL_SPECS[alias].copy()


def create_embedder(config, alias: str):
    spec = model_spec(config, alias)
    return SentenceEmbedder(
        spec["name"], spec["revision"], config.cache_dir,
        config.seed, config.cpu_threads, config.batch_size,
    )


class SentenceEmbedder:
    def __init__(self, model_name: str, revision: str, cache_dir: Path,
                 seed: int, cpu_threads: int, batch_size: int):
        import torch
        from sentence_transformers import SentenceTransformer

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(cpu_threads)
        torch.use_deterministic_algorithms(True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        try:
            self.model = SentenceTransformer(
                model_name, revision=revision, device="cpu",
                cache_folder=str(cache_dir), trust_remote_code=False,
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(
                "Could not load the embedding model. The first run needs internet "
                "access to Hugging Face; check model_name/model_revision and the cache."
            ) from error
        self.model.eval()

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding input must contain non-empty strings.")
        # Word counts do not equal subword token counts: reject silent truncation.
        lengths = self.model.tokenizer(
            texts, padding=False, truncation=False, return_length=True
        )["length"]
        for position, length in enumerate(lengths):
            if length > self.model.max_seq_length:
                raise ValueError(
                    f"Text {position} has {length} tokens; model limit is "
                    f"{self.model.max_seq_length}. Reduce chunk_size_words or shorten the query."
                )
        vectors = self.model.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)
