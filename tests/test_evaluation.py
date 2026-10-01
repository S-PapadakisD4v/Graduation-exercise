import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data_loader import load_queries
from src.evaluation import evaluate_ranking, rank_documents
from src.vector_store import VectorStore


class MetricTests(unittest.TestCase):
    def test_all_metrics_against_numpy_and_score_direction(self):
        vectors = np.array([[2, 1, 0], [-1, 3, 2], [0, -2, 1]], dtype=np.float32)
        query = np.array([[2, 2, 1]], dtype=np.float32)
        chunks = [{"chunk_id": str(i), "document_id": str(i)} for i in range(3)]
        documents = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        unit_query = query[0] / np.linalg.norm(query[0])
        expected = {
            "cosine": documents @ unit_query,
            "euclidean": np.linalg.norm(documents - unit_query, axis=1),
            "manhattan": np.abs(documents - unit_query).sum(axis=1),
        }
        for metric, values in expected.items():
            with self.subTest(metric=metric):
                store = VectorStore.build(vectors, chunks, metric)
                results = store.search(query, 3)
                order = np.argsort(-values if metric == "cosine" else values)
                self.assertEqual([r["chunk_id"] for r in results], [str(i) for i in order])
                np.testing.assert_allclose([r["score"] for r in results], values[order], atol=1e-6)
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary)
                    store.save(path, {"metric": metric})
                    loaded = VectorStore.load(path, {"metric": metric}, chunks, metric)
                    self.assertEqual(loaded.search(query, 3), results)

    def test_euclidean_is_not_squared_l2(self):
        chunks = [{"chunk_id": "a", "document_id": "a"}]
        store = VectorStore.build(np.array([[-1, 0]]), chunks, "euclidean")
        self.assertAlmostEqual(store.search(np.array([[1, 0]]), 1)[0]["score"], 2.0)

    def test_unknown_metric_rejected(self):
        with self.assertRaises(ValueError):
            VectorStore.build(np.ones((1, 2)), [{"chunk_id": "a"}], "unknown")


class EvaluationTests(unittest.TestCase):
    def test_document_deduplication_keeps_best_evidence(self):
        chunks = [{"document_id": "a", "chunk_id": "a::0", "rank": 1},
                  {"document_id": "a", "chunk_id": "a::1", "rank": 2},
                  {"document_id": "b", "chunk_id": "b::0", "rank": 3}]
        documents = rank_documents(chunks)
        self.assertEqual([r["document_id"] for r in documents], ["a", "b"])
        self.assertEqual([r["rank"] for r in documents], [1, 2])
        self.assertEqual(documents[0]["chunk_id"], "a::0")

    def test_hit_rate_and_recall_are_distinct_with_multiple_labels(self):
        scores = evaluate_ranking(["wrong", "a", "other", "another", "b"], ["a", "b"])
        self.assertEqual(scores["accuracy_at_1"], 0)
        self.assertEqual(scores["hit_rate_at_3"], 1)
        self.assertEqual(scores["recall_at_3"], 0.5)
        self.assertEqual(scores["recall_at_5"], 1)
        self.assertEqual(scores["reciprocal_rank"], 0.5)

    def test_mrr_uses_full_ranking_and_no_hit_scores_zero(self):
        self.assertAlmostEqual(evaluate_ranking(["1", "2", "3", "4", "5", "a"], ["a"])["reciprocal_rank"], 1 / 6)
        scores = evaluate_ranking(["wrong"], ["a"])
        self.assertTrue(all(value == 0 for value in scores.values()))

    def test_invalid_evaluation_labels_and_duplicate_ranking(self):
        for ranking, labels in [(["a"], []), (["a", "a"], ["a"]), (["a"], ["a", "a"])]:
            with self.assertRaises(ValueError):
                evaluate_ranking(ranking, labels)

    def test_query_loader_rejects_bad_labels_and_duplicates(self):
        valid = {"id": "q", "query": "Question?", "relevant_document_ids": ["a"]}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "queries.json"
            path.write_text(json.dumps([valid]), encoding="utf-8")
            self.assertEqual(load_queries(path, {"a"}), [valid])
            for payload in [[], [valid, valid], [{**valid, "query": " "}],
                            [{**valid, "relevant_document_ids": []}],
                            [{**valid, "relevant_document_ids": ["unknown"]}],
                            [{**valid, "relevant_document_ids": ["a", "a"]}]]:
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_queries(path, {"a"})


if __name__ == "__main__":
    unittest.main()
