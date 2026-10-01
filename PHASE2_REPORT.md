# Αναφορά ολοκλήρωσης φάσης 2

Η δεύτερη φάση επεκτείνει το υπάρχον project. Το αρχικό dataset, preprocessing, chunking, baseline weights και index διατηρήθηκαν. Η προηγούμενη εντολή του baseline επιβεβαιώθηκε με ακριβώς ίδια chunk IDs και cosine scores.

## Αρχεία που άλλαξαν

- `main.py`: επιλογή model/metric και χωριστά CLI caches.
- `config.json`, `src/config.py`: προαιρετικά defaults για model, metric, queries και experiment Top-K, με συμβατότητα phase-1 config.
- `src/embeddings.py`: κοινή factory και κατάλογος fixed model revisions.
- `src/vector_store.py`: FAISS cosine/L2/L1, πραγματική Euclidean απόσταση, αποθήκευση μετρικής.
- `src/data_loader.py`: validation των queries και relevance labels.
- `data/queries.json`: 24 queries, με διατήρηση των αρχικών 12.
- `data/README.md`, `README.md`: τεκμηρίωση της φάσης 2.
- `requirements.txt`, `requirements-lock.txt`: matplotlib/psutil και πλήρες dependency snapshot.
- `tests/test_baseline.py`: 24-query dataset και backward config compatibility.

## Νέα αρχεία κώδικα/τεκμηρίωσης

- `run_experiments.py`: κοινά inputs, απομονωμένη διεργασία ανά μοντέλο, timings/RSS, CSV και manifest.
- `src/evaluation.py`: document deduplication και Hit/Recall/MRR.
- `src/plots.py`: τρία επιστημονικά γραφήματα μέσω Matplotlib.
- `tests/test_evaluation.py`: μαθηματικοί έλεγχοι μετρικών, labels, rankings και evaluation.
- `PHASE2_REPORT.md`: η παρούσα αναφορά.

## Ακριβή μοντέλα

- `sbert`: `sentence-transformers/all-MiniLM-L6-v2`, 384 διαστάσεις.
- `mpnet`: `sentence-transformers/all-mpnet-base-v2`, 768 διαστάσεις.
- `roberta`: `sentence-transformers/all-distilroberta-v1`, 768 διαστάσεις.
Τα revisions βρίσκονται στο config/registry και στο manifest. Όλα είναι local English encoders.

## Evaluation και συνθήκες

Accuracy@1 / Hit@1, Hit@3, Recall@3, Recall@5 και full-ranking MRR, σε διαφορετικά documents. Κάθε document κρατά το καλύτερο chunk του. Ίδια 12 documents, 24 chunks, 24 queries, seed 42, CPU, δύο threads, 80-word windows και overlap 20. Experiment Top-K=5 documents. Όλες οι similarity/distance μετρικές εφαρμόζονται σε unit vectors.

## Εκτέλεση

```powershell
.\.venv\Scripts\python.exe run_experiments.py
```

Μικρό run: `run_experiments.py --models sbert --metrics cosine`. Ένα query: `main.py --model mpnet --metric euclidean --query "What does a flat FAISS index do when searching document vectors?"`.

## Έξοδοι

- `results/experiments/summary.csv`: 9 συνδυασμοί model/metric.
- `results/experiments/per_query.csv`: 216 γραμμές.
- `results/experiments/rankings.csv`: 2592 γραμμές με ranks, relevance και raw scores.
- `results/experiments/manifest.json`, `chunks.json`, model JSONs και FAISS indexes.
- `results/plots/retrieval_performance.png`, `embedding_time.png`, `query_time.png`.

## Αποτελέσματα πραγματικού test run

| Model | Metric | Accuracy@1 | Hit@3 | Recall@3 | Recall@5 | MRR | Embedding time (s) | Mean query (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sbert | cosine | 0.8750 | 1.0000 | 0.9792 | 0.9792 | 0.9306 | 0.313 | 7.89 |
| sbert | euclidean | 0.8750 | 1.0000 | 0.9792 | 0.9792 | 0.9306 | 0.313 | 7.90 |
| sbert | manhattan | 0.8750 | 1.0000 | 0.9792 | 0.9792 | 0.9375 | 0.313 | 7.90 |
| mpnet | cosine | 0.8333 | 1.0000 | 0.9792 | 1.0000 | 0.9097 | 1.859 | 48.25 |
| mpnet | euclidean | 0.8333 | 1.0000 | 0.9792 | 1.0000 | 0.9097 | 1.859 | 48.26 |
| mpnet | manhattan | 0.8750 | 1.0000 | 0.9792 | 1.0000 | 0.9375 | 1.859 | 48.27 |
| roberta | cosine | 0.9167 | 1.0000 | 0.9792 | 1.0000 | 0.9583 | 0.934 | 23.41 |
| roberta | euclidean | 0.9167 | 1.0000 | 0.9792 | 1.0000 | 0.9583 | 0.934 | 23.42 |
| roberta | manhattan | 0.8750 | 1.0000 | 0.9792 | 1.0000 | 0.9375 | 0.934 | 23.42 |

Οι χρόνοι αφορούν ένα run σε αυτόν τον υπολογιστή. Το query time είναι encoding + retrieval. Το ίδιο encoding time χρησιμοποιείται για τις τρεις μετρικές ενός μοντέλου. Το πλήρες CSV περιλαμβάνει model loading, query encoding, search/retrieval, dimension, actual input limit και process RSS snapshots.

## Επαλήθευση

- 21 tests πέρασαν και το `pip check` δεν βρήκε ασυμβατότητες.
- Ολόκληρο το experiment ολοκληρώθηκε με cached weights και `HF_HUB_OFFLINE=1`.
- Ελέγχθηκαν οι αριθμοί γραμμών και επανυπολογίστηκαν ανεξάρτητα οι ανά-query μετρικές και οι συνολικοί μέσοι όροι από τα CSV.
- Ελέγχθηκαν shared dataset/query/chunk fingerprints, μοναδικά documents και score ordering.
- Τα τρία PNG ελέγχθηκαν ως έγκυρα αρχεία και οπτικά για labels/layout.
- Το CLI δοκιμάστηκε με sbert/cosine, mpnet/euclidean και roberta/manhattan.
- Το αρχικό baseline επαναχρησιμοποίησε το παλιό index χωρίς αλλαγή signature ή scores.

## Περιορισμοί και προβλήματα

Το USE αναβλήθηκε επειδή απαιτεί δεύτερη στοίβα TensorFlow/TF Hub και επιπλέον dependency management. Δεν χρησιμοποιείται άλλο μοντέλο με το όνομα USE. Οι 24 χειροποίητες queries είναι development δεδομένα και δεν αποτελούν ανεξάρτητο held-out benchmark. Το corpus 12 documents δεν επιτρέπει γενικά συμπεράσματα: τα υψηλά Recall και η επιτυχία της DistilRoBERTa εδώ είναι παρατηρήσεις μόνο για αυτό το δείγμα.

Cosine και Euclidean έχουν ίδια κατάταξη σε unit vectors, όπως αναμενόταν. Τα raw scores δεν συγκρίνονται μεταξύ metrics. RSS σημαίνει στιγμιαία μνήμη διεργασίας, όχι peak RAM. Οι χρόνοι μιας διέλευσης δεν είναι στατιστικό performance benchmark. Τα model loading timings μπορεί να περιλαμβάνουν download σε άλλον υπολογιστή αν δεν υπάρχει cache.

Η προειδοποίηση του Matplotlib για μη εγγράψιμο default cache διορθώθηκε με project-local `.cache/matplotlib`. Η προειδοποίηση του Hugging Face για Windows symlinks δεν εμπόδισε τη λήψη ή τη λειτουργία· το cache χρησιμοποίησε αντίγραφα αρχείων.

Η φάση 2 ολοκληρώνεται εδώ. Δεν προστέθηκαν generation, OpenAI embeddings, BLEU, ROUGE, METEOR ή τελικό chatbot.
