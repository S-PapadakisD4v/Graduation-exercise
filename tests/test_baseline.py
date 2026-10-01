import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data_loader import load_documents
from src.preprocessing import chunk_documents, clean_text
from src.retrieval import retrieve
from src.vector_store import VectorStore


ROOT = Path(__file__).resolve().parents[1]


class DataTests(unittest.TestCase):
    def test_preprocessing_preserves_meaning(self):
        self.assertEqual(clean_text("  A\tSentence!\nCafé  "), "A Sentence! Café")
        self.assertEqual(clean_text("Ａ  text"), "A text")

    def test_chunk_boundaries_overlap_and_source(self):
        document = {"id": "doc", "title": "Example", "text": "a b c d e f g h i"}
        chunks = chunk_documents([document], size=4, overlap=1)
        self.assertEqual([c["text"] for c in chunks], ["a b c d", "d e f g", "g h i"])
        self.assertEqual([(c["start_word"], c["end_word"]) for c in chunks], [(0, 4), (3, 7), (6, 9)])
        self.assertEqual(len({c["chunk_id"] for c in chunks}), 3)
        self.assertTrue(all(c["document_id"] == "doc" for c in chunks))

    def test_no_redundant_tail_and_short_document(self):
        documents = [{"id": "a", "title": "A", "text": "a b c d"},
                     {"id": "b", "title": "B", "text": "e f"}]
        chunks = chunk_documents(documents, 4, 2)
        self.assertEqual(len(chunks), 2)

    def test_invalid_chunking(self):
        document = {"id": "doc", "title": "Example", "text": "a b c"}
        for size, overlap in [(0, 0), (3, 3), (3, -1), (True, 0)]:
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                chunk_documents([document], size, overlap)
        with self.assertRaises(ValueError):
            chunk_documents([{**document, "text": "\t\n"}], 3, 0)

    def test_loader_rejects_invalid_documents(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "documents.json"
            document = {"id": "a", "title": "A", "text": "content"}
            for payload in [[], {}, [document, document], [{"id": "a"}], [123], [{**document, "text": " "}]]:
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    load_documents(path)

    def test_fixed_dataset_and_labels(self):
        documents = load_documents(ROOT / "data/documents.json")
        queries = json.loads((ROOT / "data/queries.json").read_text(encoding="utf-8"))
        ids = {doc["id"] for doc in documents}
        self.assertEqual(len(documents), 12)
        self.assertEqual(len(queries), 24)
        self.assertEqual(len({query["id"] for query in queries}), len(queries))
        for query in queries:
            self.assertTrue(query["query"].strip())
            self.assertTrue(query["reference_answer"].strip())
            self.assertTrue(query["relevant_document_ids"])
            self.assertTrue(set(query["relevant_document_ids"]) <= ids)

    def test_config_paths_and_validation(self):
        raw = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            config = load_config(path)
            self.assertEqual(config.dataset_path, Path(temporary).resolve() / "data/documents.json")
            old_config = {key: value for key, value in raw.items()
                          if key not in ("queries_path", "default_model", "default_metric", "experiment_top_k")}
            path.write_text(json.dumps(old_config), encoding="utf-8")
            old = load_config(path)
            self.assertEqual(old.default_model, "sbert")
            self.assertEqual(old.default_metric, "cosine")
            self.assertEqual(old.queries_path, Path(temporary).resolve() / "data/queries.json")
            for changes in [{"top_k": 0}, {"seed": -1}, {"seed": 2**32},
                            {"batch_size": True}, {"chunk_overlap_words": 80}, {"unknown": 1}]:
                path.write_text(json.dumps({**raw, **changes}), encoding="utf-8")
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    load_config(path)


class VectorTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [{"chunk_id": str(i), "document_id": str(i), "title": str(i),
                        "text": f"passage {i}"} for i in range(3)]
        self.vectors = np.array([[2, 0], [1, 1], [-2, 0]], dtype=np.float32)
        self.store = VectorStore.build(self.vectors, self.chunks)
        self.signature = {"model": "test", "data": "fixed"}

    def test_cosine_against_independent_numpy_calculation(self):
        query = np.array([[5, 0]], dtype=np.float32)
        original = self.vectors.copy()
        results = self.store.search(query, 3)
        expected = (self.vectors @ query[0]) / (
            np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(query[0])
        )
        self.assertEqual([r["chunk_id"] for r in results], ["0", "1", "2"])
        np.testing.assert_allclose([r["cosine_similarity"] for r in results], expected, atol=1e-6)
        np.testing.assert_array_equal(self.vectors, original)

    def test_top_k_larger_than_corpus(self):
        self.assertEqual(len(self.store.search(np.array([[1, 0]]), 50)), 3)

    def test_invalid_vectors_and_query_dimensions(self):
        for vectors in [np.zeros((1, 2)), np.array([[np.nan, 0]]),
                        np.array([[np.inf, 1]]), np.empty((0, 2)), np.array([1, 2])]:
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                VectorStore.build(vectors, self.chunks)
        for query in [np.array([[1, 2, 3]]), np.ones((2, 2))]:
            with self.assertRaises(ValueError):
                self.store.search(query, 2)
        with self.assertRaises(ValueError):
            self.store.search(np.ones((1, 2)), 0)
        with self.assertRaises(ValueError):
            VectorStore.build(self.vectors[:2], self.chunks)

    def test_saved_index_unicode_path_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ελληνικός φάκελος"
            self.store.save(path, self.signature)
            loaded = VectorStore.load(path, self.signature, self.chunks)
            self.assertEqual(loaded.search(np.array([[1, 0]]), 3), self.store.search(np.array([[1, 0]]), 3))

    def test_stale_or_corrupt_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            self.store.save(path, self.signature)
            with self.assertRaisesRegex(ValueError, "rebuild"):
                VectorStore.load(path, {"model": "changed"}, self.chunks)
            with self.assertRaisesRegex(ValueError, "rebuild"):
                VectorStore.load(path, self.signature, [{**self.chunks[0], "text": "changed"}])
            (path / "index.faiss").write_bytes(b"corrupted index")
            with self.assertRaisesRegex(ValueError, "checksum"):
                VectorStore.load(path, self.signature, self.chunks)

    def test_empty_query_rejected_before_encoding(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            retrieve(" \t\n ", None, self.store, 3)


if __name__ == "__main__":
    unittest.main()
