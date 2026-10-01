# Abstract

The choice of sentence embeddings affects which passages are retrieved for a question and which information becomes available to a Retrieval-Augmented Generation (RAG) system. This thesis investigates that effect using a simple system that runs locally, with shared data and fixed settings. Its aim is to provide a transparent comparison of retrieval performance, generated-answer quality, and execution time.

Three Sentence Transformers checkpoints are compared: MiniLM (SBERT), `sentence-transformers/all-MiniLM-L6-v2`; MPNet, `sentence-transformers/all-mpnet-base-v2`; and DistilRoBERTa, `sentence-transformers/all-distilroberta-v1`. The dataset comprises 12 English documents and 24 fixed questions with reference answers and document-level relevance labels. Following basic preprocessing, the documents are divided into 24 chunks of up to 80 words, with a 20-word overlap. Embeddings are normalized to unit length and stored in exhaustive FAISS indexes.

Retrieval is assessed using Cosine Similarity, Euclidean Distance, and Manhattan Distance, with Accuracy@1, Recall@3, Recall@5, and MRR over the complete document ranking. The RAG comparison keeps Cosine Similarity, the first three chunks, the prompt, and the local `Qwen/Qwen2.5-0.5B-Instruct` generator fixed, using greedy decoding. The 72 generated answers are evaluated through mean sentence BLEU-4, ROUGE-1/ROUGE-L F1, and METEOR. Encoding, retrieval, and generation times are also recorded.

With Cosine Similarity, DistilRoBERTa achieves the highest Accuracy@1, 0.9167, and MRR, 0.9583. Euclidean Distance produces identical retrieval metrics because of the shared normalization. For RAG answers, MPNet obtains the highest ROUGE-L F1, 0.2369, whereas DistilRoBERTa achieves the highest METEOR, 0.3295. MiniLM (SBERT) has the lowest measured encoding time for the 24 chunks, at 0.2486 seconds.

The findings reveal different trade-offs across criteria rather than a universally superior encoder. Better retrieval performance does not consistently translate into higher answer scores. These conclusions are limited to the small development set and the recorded CPU run. There is no independent held-out benchmark, statistical testing, or completed human evaluation. Automatic metrics do not establish the correctness or grounding of every answer.

**Keywords:** Retrieval-Augmented Generation (RAG), sentence embeddings, semantic retrieval, Sentence Transformers, FAISS, semantic similarity, retrieval evaluation.
