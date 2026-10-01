import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from run_rag_experiments import empty_row, summarize, write_manual
from src.answer_evaluation import AnswerEvaluator
from src.generation import load_generation_config, load_prompt
from src.rag import RagQuestionError, build_context, run_rag_question, validate_rag_item
from src.vector_store import VectorStore


ROOT = Path(__file__).resolve().parents[1]


class RagTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"chunk_id": "a::0", "document_id": "a", "text": "Evidence for a."},
            {"chunk_id": "a::1", "document_id": "a", "text": "More evidence for a."},
            {"chunk_id": "b::0", "document_id": "b", "text": "Evidence for b."},
        ]
        self.store = VectorStore.build(np.array([[1, 0], [1, 0.1], [0, 1]]), self.chunks)
        self.encoder = SimpleNamespace(encode=lambda texts: np.array([[1, 0]], dtype=np.float32))
        self.item = {"id": "q", "query": "Question?", "reference_answer": "Evidence.",
                     "relevant_document_ids": ["a", "b"]}
        self.generator = SimpleNamespace(generate=lambda question, context: {
            "generated_answer": "Evidence.", "generation_seconds": 0.1,
            "prompt_tokens": 10, "output_tokens": 4, "output_truncated": False,
        })
        self.evaluator = SimpleNamespace(score=lambda reference, answer: {
            "bleu": 0.2, "rouge_1": 1.0, "rouge_l": 1.0, "meteor": 0.9,
        })

    def test_context_contains_only_supplied_chunks(self):
        context = build_context(self.chunks[:2])
        self.assertIn("[a::0] Evidence for a.", context)
        self.assertNotIn("b::0", context)
        with self.assertRaises(ValueError):
            build_context([])

    def test_rag_uses_chunk_top_k_but_separate_document_evaluation(self):
        result = run_rag_question("Question?", self.encoder, self.store, self.generator,
                                  2, self.item, self.evaluator)
        self.assertEqual(json.loads(result["retrieved_chunk_ids"]), ["a::0", "a::1"])
        self.assertEqual(result["recall_at_3"], 1)
        self.assertEqual(result["context_document_recall"], 0.5)
        self.assertEqual(result["generated_answer"], "Evidence.")
        self.assertEqual(result["rouge_l"], 1)

    def test_generation_failure_retains_retrieved_evidence(self):
        generator = SimpleNamespace(generate=lambda q,c: (_ for _ in ()).throw(RuntimeError("failed")))
        with self.assertRaises(RagQuestionError) as caught:
            run_rag_question("Question?", self.encoder, self.store, generator, 2)
        self.assertIn("a::0", caught.exception.partial_result["retrieved_chunk_ids"])
        self.assertIn("total_rag_seconds", caught.exception.partial_result)

    def test_invalid_items(self):
        for item in [None, {**self.item, "reference_answer": " "},
                     {**self.item, "relevant_document_ids": ["unknown"]}]:
            with self.assertRaises(ValueError):
                validate_rag_item(item, {"a", "b"})

    def test_config_greedy_validation_and_prompt_placeholders(self):
        rag = load_generation_config(ROOT / "rag_config.json")
        template = load_prompt(rag.prompt_path)
        self.assertIn("Context:\nCONTEXT", template.format(context="CONTEXT", question="QUESTION"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            payload = json.loads((ROOT / "rag_config.json").read_text(encoding="utf-8"))
            payload["do_sample"] = True
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_generation_config(path)
            prompt_path = Path(directory) / "prompt.txt"
            prompt_path.write_text("{context} {question} {unknown}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_prompt(prompt_path)

    def test_failed_questions_are_not_zero_scored_and_manual_ratings_survive(self):
        rag = load_generation_config(ROOT / "rag_config.json")
        good = empty_row(self.item, "sbert", "cosine", rag, 3)
        good.update(run_rag_question("Question?", self.encoder, self.store, self.generator,
                                     3, self.item, self.evaluator))
        good["status"] = "ok"
        failed = empty_row({**self.item, "id": "bad"}, "sbert", "cosine", rag, 3)
        failed["error"] = "failed"
        summary = summarize([good, failed])[0]
        self.assertEqual(summary["successful_questions"], 1)
        self.assertEqual(summary["failed_questions"], 1)
        self.assertEqual(summary["rouge_l"], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            original = write_manual([good], path)
            original.write_text("question,correctness,relevance,groundedness,notes\nQ,5,4,5,checked\n", encoding="utf-8-sig")
            annotated = original.read_bytes()
            new_path = write_manual([good], path)
            self.assertNotEqual(original, new_path)
            self.assertEqual(original.read_bytes(), annotated)

    def test_saved_phase_two_index_reused_without_document_encoding(self):
        from src.config import load_config
        from src.retrieval import prepare_retriever
        config = load_config(ROOT / "config.json")
        if not (config.results_dir / "experiments/indexes/sbert/cosine/index.faiss").exists():
            self.skipTest("Phase-2 cache not present; run retrieval experiments to test cache reuse.")
        encoder = SimpleNamespace(dimension=384, encode=lambda _: self.fail("Document encoding should not run"))
        with patch("src.embeddings.create_embedder", return_value=encoder):
            _, store, setup = prepare_retriever(config, "sbert", "cosine")
        self.assertTrue(setup["index_reused"])
        self.assertEqual(store.index.ntotal, 24)

    def test_experiment_continues_after_invalid_question(self):
        import csv
        from run_rag_experiments import run

        self.generator.load_seconds = 0.0
        self.generator.prompt_template = "{context} {question}"
        self.generator.tokenizer = SimpleNamespace(chat_template="fixed")
        self.evaluator.wordnet = SimpleNamespace(get_version=lambda: "3.0")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "documents.json").write_text(json.dumps([
                {"id": "a", "title": "A", "text": "Evidence A"},
                {"id": "b", "title": "B", "text": "Evidence B"},
            ]), encoding="utf-8")
            (path / "queries.json").write_text(json.dumps([
                {**self.item, "id": "bad", "reference_answer": ""}, self.item,
            ]), encoding="utf-8")
            config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
            config.update(dataset_path="documents.json", queries_path="queries.json",
                          results_dir="results", cache_dir=str(ROOT / ".cache/models"))
            (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            args = SimpleNamespace(config=path / "config.json", rag_config=ROOT / "rag_config.json",
                                   top_k=None, models=["sbert"], metrics=["cosine"],
                                   question_ids=None, limit=None, output_dir=path / "output")
            with patch("run_rag_experiments.LocalGenerator", return_value=self.generator), \
                 patch("run_rag_experiments.AnswerEvaluator", return_value=self.evaluator), \
                 patch("run_rag_experiments.prepare_retriever", return_value=(self.encoder, self.store, {})), \
                 patch("src.rag_plots.save_rag_plots"):
                run(args)
            with (args.output_dir / "per_question.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["status"] for row in rows], ["error", "ok"])
            self.assertEqual(rows[0]["bleu"], "")
            self.assertEqual(rows[1]["generated_answer"], "Evidence.")


class AnswerMetricTests(unittest.TestCase):
    def test_identical_empty_and_unrelated_answers(self):
        evaluator = AnswerEvaluator(ROOT / ".cache/nltk_data")
        reference = "A sentence encoder represents text as a dense numerical vector."
        identical = evaluator.score(reference, reference)
        unrelated = evaluator.score(reference, "An orange cat sleeps outside.")
        self.assertAlmostEqual(identical["bleu"], 1.0)
        self.assertAlmostEqual(identical["rouge_1"], 1.0)
        self.assertAlmostEqual(identical["rouge_l"], 1.0)
        self.assertGreater(identical["meteor"], 0.99)
        self.assertTrue(all(0 <= value <= 1 for value in unrelated.values()))
        self.assertTrue(all(value == 0 for value in evaluator.score(reference, "").values()))
        with self.assertRaises(ValueError):
            evaluator.score("", reference)


if __name__ == "__main__":
    unittest.main()
