# Αναφορά ολοκλήρωσης φάσης 3

Προστέθηκε απλό local RAG πάνω στο υπάρχον retrieval σύστημα. Πριν από τις αλλαγές επιβεβαιώθηκαν τα 21 προηγούμενα tests, το αρχικό baseline και όλοι οι retrieval συνδυασμοί. Documents, 24 queries/reference answers, preprocessing, chunking και FAISS αρχιτεκτονική παρέμειναν ίδια.

## Νέα αρχεία

- `rag_config.json`: σταθερό generation model/revision, Top-K=3, max_new_tokens=96, max_input_tokens=1536, greedy decoding.
- `prompts/rag_prompt.txt`: ένα κοινό prompt context/question για όλα τα experiments.
- `src/generation.py`: local Hugging Face generator και έλεγχοι input/output.
- `src/rag.py`: context construction, κοινή RAG ροή και partial failures.
- `src/answer_evaluation.py`: sentence BLEU-4, ROUGE-1/L F1 και πραγματικό NLTK METEOR με WordNet.
- `src/rag_plots.py`: χρήσιμα RAG plots, με παράλειψη σταθερού retrieval scatter.
- `prepare_rag_resources.py`: εφάπαξ λήψη model/WordNet.
- `run_rag.py`: μία ερώτηση από CLI.
- `run_rag_experiments.py`: κοινά evaluation items, CSV/manifest, errors ανά ερώτηση και manual evaluation template.
- `tests/test_rag.py`: tests νέας ροής, μετρικών και failure handling.
- `PHASE3_REPORT.md`: η παρούσα αναφορά.

## Υπάρχοντα αρχεία που άλλαξαν

- `src/retrieval.py`: helper cache loading που επαναχρησιμοποιεί τα phase-2 FAISS indexes. Η υπάρχουσα `retrieve` δεν άλλαξε.
- `requirements.txt`, `requirements-lock.txt`: NLTK και rouge-score, με πλήρες snapshot.
- `README.md`: νέο section RAG Pipeline, εκτέλεση, μετρικές, manual rubric και περιορισμοί.
Το `main.py`, το `run_experiments.py`, τα δεδομένα, το embedding interface και το vector store δεν άλλαξαν.

## Generator και prompt

Ένα μόνο `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775`, CPU/float32, seed 42, δύο threads, greedy decoding χωρίς sampling. Το prompt ζητά σύντομη απάντηση μόνο από το context και συγκεκριμένο μήνυμα ανεπαρκούς τεκμηρίωσης. Το ακριβές prompt και Qwen chat template αποθηκεύονται στο manifest.

## Εκτέλεση

```powershell
.\.venv\Scripts\python.exe prepare_rag_resources.py
.\.venv\Scripts\python.exe run_rag.py --model mpnet --query "How does a language model use retrieved passages to answer a question?"
.\.venv\Scripts\python.exe run_rag_experiments.py
```

Η πρώτη εντολή χρειάζεται μόνο για εφάπαξ λήψη resources, η οποία έχει ήδη ολοκληρωθεί. Το πλήρες experiment υποστηρίζει 24 queries × 3 models × 3 metrics = 216 cases. Ο ελεγχόμενος πραγματικός test run έγινε με `--question-ids q02 q08 q17`: 27 cases.

## Αποτελέσματα test run

| Encoder | Metric | Accuracy@1 | Recall@3 | Context recall | BLEU | ROUGE-1 | ROUGE-L | METEOR | Mean total (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sbert | cosine | 1.0000 | 0.8333 | 0.8333 | 0.0334 | 0.2654 | 0.2145 | 0.3341 | 4.789 |
| sbert | euclidean | 1.0000 | 0.8333 | 0.8333 | 0.0334 | 0.2654 | 0.2145 | 0.3341 | 4.783 |
| sbert | manhattan | 1.0000 | 0.8333 | 0.8333 | 0.0356 | 0.2959 | 0.2450 | 0.3157 | 4.321 |
| mpnet | cosine | 1.0000 | 0.8333 | 0.8333 | 0.0370 | 0.3350 | 0.2814 | 0.3497 | 4.011 |
| mpnet | euclidean | 1.0000 | 0.8333 | 0.8333 | 0.0370 | 0.3350 | 0.2814 | 0.3497 | 4.005 |
| mpnet | manhattan | 1.0000 | 0.8333 | 0.8333 | 0.0370 | 0.3350 | 0.2814 | 0.3497 | 4.016 |
| roberta | cosine | 1.0000 | 0.8333 | 0.8333 | 0.0274 | 0.3644 | 0.2290 | 0.3270 | 3.450 |
| roberta | euclidean | 1.0000 | 0.8333 | 0.8333 | 0.0274 | 0.3644 | 0.2290 | 0.3270 | 3.467 |
| roberta | manhattan | 1.0000 | 0.8333 | 0.8333 | 0.0266 | 0.3451 | 0.2145 | 0.2598 | 4.517 |

Το run ολοκληρώθηκε χωρίς errors. Όλα τα indexes φορτώθηκαν από το υπάρχον cache· δεν επανυπολογίστηκαν document embeddings. Cosine/Euclidean έδωσαν ίδια απάντηση ανά model/question στο subset. Όλοι είχαν Accuracy@1=1, αλλά τα context chunks και οι answer metrics δεν ήταν τα ίδια.

Στο `q17`, η απάντηση με MiniLM/cosine εισήγαγε μη τεκμηριωμένο ισχυρισμό για αποθήκευση πολλαπλών εκδόσεων passages. Άρα σωστό πρώτο document δεν εγγυάται grounded απάντηση. Αυτή είναι ποιοτική παρατήρηση από την ανάγνωση των εξόδων, όχι συμπληρωμένη ανθρώπινη βαθμολογία. Το manual CSV παραμένει κενό για πραγματική αξιολόγηση.

## Πού βρίσκονται τα artifacts

- `results/latest_rag.json`: πραγματική μεμονωμένη ερώτηση με MPNet, περίπου 5.7 s generation.
- `results/rag_experiments/per_question.csv`: 27 rows με chunks/context, απάντηση, retrieval/answer metrics και timings.
- `results/rag_experiments/summary.csv`: 9 συνοπτικές γραμμές.
- `results/rag_experiments/manual_evaluation.csv`: 27 rows με κενά correctness/relevance/groundedness/notes.
- `results/rag_experiments/manifest.json`: hashes, prompt, revisions/settings, cache sources και status.
- `results/plots/rag_rouge.png`, `rag_meteor.png`, `rag_total_time.png`.
Το retrieval–quality scatter παραλείφθηκε επειδή το context recall ήταν ίδιο σε όλους τους συνδυασμούς. Το script θα το δημιουργήσει σε run όπου αυτή η τιμή μεταβάλλεται.

## Επαλήθευση και errors

Πέρασαν 30 tests και το pip check. Εκτελέστηκαν μία πραγματική RAG ερώτηση και 27 πραγματικές RAG περιπτώσεις offline. Επανυπολογίστηκαν τα answer scores από τα CSV, οι συνολικοί μέσοι όροι και το context recall. Τα document retrieval scores αντιστοιχούν στην προηγούμενη φάση. Ελέγχθηκαν τα 3 PNG ως αρχεία και οπτικά.

Test με πρώτο invalid evaluation item επιβεβαίωσε ότι το επόμενο question ολοκληρώνεται και σώζεται. Tests επιβεβαίωσαν διατήρηση retrieved evidence σε generation failure και προστασία ήδη συμπληρωμένων manual ratings. Failed rows έχουν κενές answer metrics, με σαφή failure counts.

## Περιορισμοί

- Πρόκειται για τρεις development ερωτήσεις, όχι ανεξάρτητο benchmark ή τελική σύγκριση της πτυχιακής.
- BLEU/ROUGE/METEOR είναι overlap metrics με περιορισμένη ευελιξία. Δεν μετρούν πλήρως σημασιολογική ορθότητα ή groundedness.
- Το μικρό LLM μπορεί να παράγει ατεκμηρίωτες εξηγήσεις ή να αγνοεί το ζητούμενο μήκος/abstention. Παραμένει ένα μόνο LLM, χωρίς tuning ή αντικατάσταση.
- Το context παίρνει Top-3 chunks, ενώ οι υπάρχουσες retrieval metrics αξιολογούν διαφορετικά documents. Το context_document_recall κάνει αυτή τη διαφορά σαφή.
- Οι χρόνοι αφορούν τοπικό CPU και μία διέλευση, χωρίς στατιστικό profiling. Το συνολικό RAG time αποκλείει setup/loading και answer scoring.
- Η αρχική παράλληλη λήψη HF απέτυχε με Windows symlink permissions και διορθώθηκε με max_workers=1.
- Τα weights χρειάζονται χώρο στο cache και αρκετά GB RAM για float32 inference, runtimes και encoder.

Η φάση 3 σταματά εδώ. Δεν προστέθηκαν API-based LLM, OpenAI embeddings, δεύτερο LLM, fine-tuning, advanced RAG, UI ή cloud deployment.
