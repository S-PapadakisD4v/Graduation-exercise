from time import perf_counter

from src.preprocessing import clean_text


def retrieve(query: str, embedder, store, top_k: int) -> tuple[list[dict], dict]:
    query = clean_text(query)
    if not query:
        raise ValueError("Query must not be empty.")
    start = perf_counter()
    query_vector = embedder.encode([query])
    query_seconds = perf_counter() - start
    start = perf_counter()
    results = store.search(query_vector, top_k)
    search_seconds = perf_counter() - start
    return results, {
        "query_embedding_seconds": query_seconds,
        "retrieval_seconds": search_seconds,
    }


def prepare_retriever(config, alias: str, metric: str, embedder=None, document_vectors=None):
    """Reuse the existing phase-2 FAISS indexes, building only a missing cache."""
    import hashlib
    import faiss
    from src.data_loader import load_documents
    from src.embeddings import create_embedder, model_spec
    from src.preprocessing import chunk_documents
    from src.vector_store import VectorStore

    faiss.omp_set_num_threads(config.cpu_threads)
    documents = load_documents(config.dataset_path)
    chunks = chunk_documents(documents, config.chunk_size_words, config.chunk_overlap_words)
    spec = model_spec(config, alias)
    signature = {
        "experiment_version": 2, "model_name": spec["name"], "model_revision": spec["revision"],
        "dataset_sha256": hashlib.sha256(config.dataset_path.read_bytes()).hexdigest(),
        "chunk_size_words": config.chunk_size_words, "chunk_overlap_words": config.chunk_overlap_words,
        "seed": config.seed, "metric": metric, "normalization": "unit_l2",
    }
    start = perf_counter()
    if embedder is None:
        embedder = create_embedder(config, alias)
    setup = {"setup_seconds": 0.0, "index_reused": False, "document_embedding_seconds": None,
             "index_source": "", "cache_rejections": []}
    cache_path = config.results_dir / "rag_indexes" / alias / metric
    for candidate in (config.results_dir / "experiments" / "indexes" / alias / metric, cache_path):
        if candidate.exists():
            try:
                store = VectorStore.load(candidate, signature, chunks, metric)
                if store.index.d != embedder.dimension:
                    raise ValueError("Cached index dimension differs from the encoder.")
                setup.update(index_reused=True, index_source=str(candidate), setup_seconds=perf_counter() - start)
                return embedder, store, setup
            except ValueError as error:
                setup["cache_rejections"].append(str(error))
    if document_vectors is None:
        encode_start = perf_counter()
        document_vectors = embedder.encode([chunk["text"] for chunk in chunks])
        setup["document_embedding_seconds"] = perf_counter() - encode_start
    store = VectorStore.build(document_vectors, chunks, metric)
    store.save(cache_path, signature)
    setup.update(index_source=str(cache_path), setup_seconds=perf_counter() - start)
    return embedder, store, setup
