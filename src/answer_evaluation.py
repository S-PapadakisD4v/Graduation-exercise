from pathlib import Path


class AnswerEvaluator:
    def __init__(self, resource_dir: Path):
        import nltk
        from nltk.corpus import wordnet
        from nltk.tokenize import TreebankWordTokenizer
        from rouge_score import rouge_scorer

        nltk.data.path.insert(0, str(resource_dir))
        try:
            wordnet.ensure_loaded()
        except LookupError as error:
            raise RuntimeError("METEOR needs WordNet. Run prepare_rag_resources.py first.") from error
        self.wordnet = wordnet
        self.tokenizer = TreebankWordTokenizer()
        self.rouge = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

    def score(self, reference: str, answer: str) -> dict:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
        from nltk.translate.meteor_score import meteor_score

        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("Answer evaluation requires a non-empty reference answer.")
        if not isinstance(answer, str):
            raise ValueError("Generated answer must be a string.")
        reference_tokens = self.tokenizer.tokenize(reference.lower())
        answer_tokens = self.tokenizer.tokenize(answer.lower())
        if not answer_tokens:
            return {"bleu": 0.0, "rouge_1": 0.0, "rouge_l": 0.0, "meteor": 0.0}
        rouge = self.rouge.score(reference, answer)
        return {
            "bleu": float(sentence_bleu([reference_tokens], answer_tokens,
                                        smoothing_function=SmoothingFunction().method1)),
            "rouge_1": rouge["rouge1"].fmeasure,
            "rouge_l": rouge["rougeL"].fmeasure,
            "meteor": float(meteor_score([reference_tokens], answer_tokens, wordnet=self.wordnet)),
        }
