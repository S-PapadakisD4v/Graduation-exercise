# Κεφάλαιο 3 — Μεθοδολογία

## 3.1 Ερευνητική προσέγγιση

Η εργασία ακολουθεί συγκριτική πειραματική προσέγγιση με σταθερό corpus και evaluation set. Μεταβάλλεται ο sentence encoder και, στο retrieval-only σκέλος, η μετρική σύγκρισης των vectors. Οι υπόλοιπες συνθήκες διατηρούνται κοινές. Στο RAG χρησιμοποιείται μόνο Cosine Similarity, ώστε η κύρια σύγκριση να αλλάζει τον encoder και να κρατά ίδιο το generation model, το prompt και το Top-3 context.

Η πειραματική έκδοση είναι `thesis-final-v1`. Το τελικό run έχει αναγνωριστικό `20261001T110842_249594Z` και εκτελέστηκε την 1 Οκτωβρίου 2026. Η περιγραφή βασίζεται στα configurations, στα manifests, στον source code και στα raw αποτελέσματα αυτού του run [24]. Δεν αναμειγνύονται τα παλαιότερα δοκιμαστικά RAG αποτελέσματα των τριών ερωτήσεων με την τελική αξιολόγηση των 24.

## 3.2 Dataset

Το `data/documents.json` περιλαμβάνει 12 σύντομα αγγλικά κείμενα που δημιουργήθηκαν για το project. Κάθε εγγραφή έχει μοναδικό `id`, `title` και `text`. Οι θεματικές καλύπτουν sentence embeddings, RAG, Cosine Similarity similarity, chunking, FAISS, retrieval evaluation, reproducibility, lexical/semantic search, διαχωρισμό δεδομένων, answer metrics, runtime/resource costs και Euclidean Distance/Manhattan Distance distances.

Πρόκειται για μικρό, ελεγχόμενο corpus ανάπτυξης και όχι για συλλογή πραγματικών ερωτημάτων χρηστών ή δημόσιο benchmark. Η επιλογή διευκολύνει τον έλεγχο της ορθότητας της υλοποίησης και την αναγνώριση του document που αναμένεται να ανακτηθεί. Ταυτόχρονα, η στενή θεματολογία και το περιορισμένο μέγεθος μειώνουν την αντιπροσωπευτικότητα. Δεν υποστηρίζονται συμπεράσματα για ελληνικά κείμενα, μεγάλες συλλογές ή άλλα γνωστικά πεδία.

## 3.3 Προεπεξεργασία

Η `clean_text` εφαρμόζει Unicode normalization NFKC και αντικαθιστά διαδοχικούς whitespace χαρακτήρες με ένα κενό. Αφαιρεί επίσης τα αρχικά και τελικά κενά. Δεν πραγματοποιεί stopword removal, stemming ή μετατροπή του corpus σε πεζά. Η στίξη και οι λέξεις διατηρούνται. Ο ίδιος καθαρισμός εφαρμόζεται στα queries πριν από την κωδικοποίησή τους.

Η περιορισμένη επεξεργασία επιλέγεται για να διατηρείται το κείμενο αναγνώσιμο και να μη μεταβάλλονται τα συμφραζόμενα που χρησιμοποιούν οι encoders. Το lowercase/tokenization των answer metrics αποτελεί χωριστό στάδιο αξιολόγησης. Δεν πρέπει να περιγράφεται ως preprocessing των documents ή του generation context.

## 3.4 Chunking

Τα documents χωρίζονται σε παράθυρα έως 80 λέξεων με overlap 20 λέξεων. Το βήμα μεταξύ διαδοχικών παραθύρων είναι 60 λέξεις. Στο τέλος κάθε document το τελευταίο chunk μπορεί να είναι μικρότερο. Η υλοποίηση σταματά όταν έχει καλυφθεί το τέλος του κειμένου και δεν προσθέτει περιττό τελευταίο παράθυρο.

Προκύπτουν 24 chunks συνολικά. Κάθε chunk διατηρεί `chunk_id`, `document_id`, τίτλο, αρχική και τελική θέση λέξης και κείμενο. Τα ίδια όρια χρησιμοποιούνται για όλους τους encoders. Το chunking είναι word-based και δεν εγγυάται όρια προτάσεων. Πριν από το encoding ελέγχεται το πραγματικό μήκος με τον tokenizer κάθε μοντέλου, ώστε να αποφεύγεται σιωπηλό truncation.

## 3.5 Embedding models

Χρησιμοποιούνται μόνο τα τρία λειτουργικά checkpoints του project. Όλα εκτελούνται τοπικά, μέσω Sentence Transformers, χωρίς fine-tuning στο corpus. Οι τιμές διαστάσεων και layers διασταυρώθηκαν με τα αποτελέσματα και τα αποθηκευμένα model configurations. Οι model cards παρέχουν το σχετικό υπόβαθρο [6–8]. Ο Πίνακας 3.1 συνδέει τα σταθερά ονόματα του κειμένου με τα πλήρη επίσημα identifiers.

**Πίνακας 3.1 — Embedding models και πραγματικά χαρακτηριστικά.**

| Όνομα στο κείμενο | Επίσημο checkpoint / model identifier | Backbone | Embedding dimension | Local/API | Κύρια χαρακτηριστικά |
| --- | --- | --- | ---: | --- | --- |
| MiniLM (SBERT) | `sentence-transformers/all-MiniLM-L6-v2` | MiniLM, BERT-type encoder, 6 layers | 384 | Local CPU | Baseline, sentence embeddings, input limit 256 tokens |
| MPNet | `sentence-transformers/all-mpnet-base-v2` | MPNet encoder, 12 layers | 768 | Local CPU | Sentence-level checkpoint, input limit 384 tokens |
| DistilRoBERTa | `sentence-transformers/all-distilroberta-v1` | DistilRoBERTa, RoBERTa-type encoder, 6 layers | 768 | Local CPU | Sentence-level checkpoint, input limit 512 tokens |

Οι input limits είναι τα πραγματικά `max_seq_length` των sentence encoders. Δεν παρουσιάζονται ως καθολικά όρια όλων των μοντέλων της αντίστοιχης οικογένειας. Τα aliases `sbert`, `mpnet`, `roberta` χρησιμοποιούνται στα CSV και στην CLI. USE και OpenAI embeddings δεν αξιολογήθηκαν.

## 3.6 Vector indexing

Τα embeddings αποθηκεύονται ως contiguous float32 vectors και έχουν unit-L2 normalization. Η ίδια κανονικοποίηση εφαρμόζεται στα query vectors και στις τρεις μετρικές. Για Cosine Similarity χρησιμοποιείται `IndexFlatIP`, για Euclidean Distance `IndexFlatL2` και για Manhattan Distance `IndexFlat` με `METRIC_L1` [10]. Όλα τα indexes είναι εξαντλητικά, χωρίς approximate-search παραμέτρους.

Μεγαλύτερο Cosine Similarity score σημαίνει προηγούμενη θέση στην κατάταξη. Για τις δύο αποστάσεις προηγείται η μικρότερη τιμή. Η squared L2 έξοδος του FAISS μετατρέπεται σε Euclidean Distance distance με τετραγωνική ρίζα. Για normalized vectors Cosine Similarity και Euclidean Distance έχουν ισοδύναμη κατάταξη. Η επιλογή normalization είναι κοινή συνθήκη του πειράματος και πρέπει να συνοδεύει κάθε ερμηνεία της σύγκρισης metrics.

## 3.7 Retrieval pipeline

Στο retrieval-only σκέλος τα documents φορτώνονται, καθαρίζονται, χωρίζονται σε chunks και κωδικοποιούνται ανά μοντέλο. Κάθε query κωδικοποιείται μία φορά ανά encoder. Το ίδιο query vector χρησιμοποιείται στις τρεις μετρικές του συγκεκριμένου encoder. Ανακτώνται και κατατάσσονται όλα τα 24 chunks.

Για document-level evaluation κρατείται η πρώτη εμφάνιση κάθε document στο chunk ranking, δηλαδή το καλύτερα καταταγμένο chunk του. Προκύπτει πλήρες ranking 12 διαφορετικών documents. Τα CSV αναφέρουν Top-5 documents, αλλά η MRR υπολογίζεται στο πλήρες ranking. Η διαδικασία εκτελείται για 3 encoders × 3 metrics × 24 queries, δίνοντας 216 per-query γραμμές και 2.592 γραμμές πλήρους document ranking.

## 3.8 RAG pipeline

Το RAG κωδικοποιεί το query, πραγματοποιεί Cosine Similarity retrieval και επιλέγει τα πρώτα τρία chunks. Δεν αφαιρεί δεύτερο chunk του ίδιου document. Τα επιλεγμένα κείμενα συνενώνονται με τα chunk IDs τους, δημιουργώντας το context. Ο generator λαμβάνει το ακόλουθο ακριβές template, καταγεγραμμένο στο manifest [24]:

```text
You are a question-answering assistant.
Answer the question using only the provided context.
If the answer cannot be found in the context, say: "The available context does not contain enough information."
Give a brief answer in one or two sentences. Do not add unsupported facts.

Context:
{context}

Question:
{question}

Answer:
```

Χρησιμοποιείται το `Qwen/Qwen2.5-0.5B-Instruct` [18], σε CPU float32, με greedy decoding: `do_sample=false`, `num_beams=1`, `max_new_tokens=96`, `max_input_tokens=1536` και `use_cache=true`. Δεν υπάρχει ενεργή δειγματοληψία temperature/top-p/top-k. Το Qwen chat template εφαρμόζεται σε user message και προσθέτει το default system μήνυμα του tokenizer, χωρίς ξεχωριστό custom system prompt. Το ακριβές chat template παραμένει στο RAG manifest.

Αν το prompt υπερβεί το κοινό όριο εισόδου, η περίπτωση απορρίπτεται με error αντί να περικοπεί σιωπηλά. Οι reference answers χρησιμοποιούνται μόνο μετά την παραγωγή για scoring και δεν εισάγονται στο prompt. Το LLM φορτώνεται μία φορά και μοιράζεται μεταξύ των τριών encoder comparisons. Παράγονται 72 απαντήσεις συνολικά.

## 3.9 Evaluation dataset

Το `data/queries.json` περιλαμβάνει 24 εγγραφές με `id`, `query`, `reference_answer` και `relevant_document_ids`. Ελέγχονται μοναδικά IDs, μη κενές ερωτήσεις/references, duplicate question texts και έγκυρα relevance labels. Οι q08 και q17 έχουν δύο relevant documents, ενώ οι υπόλοιπες έχουν ένα. Τα labels είναι document-level και δεν προσδιορίζουν ανεξάρτητα ποιο μεμονωμένο chunk αρκεί για την απάντηση.

Οι ερωτήσεις δημιουργήθηκαν γνωρίζοντας το corpus και αποτελούν development evaluation set. Δεν υπάρχει ξεχωριστό held-out test split. Τα αρχεία επιτρέπουν την τεχνική διασταύρωση των labels, αλλά δεν περιλαμβάνουν καταγεγραμμένο ανεξάρτητο πρωτόκολλο annotation ή inter-annotator agreement.

[TO BE COMPLETED: τεκμηρίωση της προέλευσης/σύνταξης των documents, ερωτήσεων και reference answers, καθώς και του ανθρώπινου ελέγχου των relevance labels, εφόσον έχει πραγματοποιηθεί.]

## 3.10 Retrieval evaluation

Υπολογίζονται Accuracy@1, Hit@3, Recall@3, Recall@5 και reciprocal rank ανά query. Η MRR είναι ο μέσος όρος της reciprocal rank των 24 queries. Οι ορισμοί ακολουθούν την ενότητα 2.13 και την `evaluate_ranking` [24]. Κάθε relevant document μετρά μία φορά, ανεξάρτητα από τον αριθμό ανακτημένων chunks του.

Τα συγκεντρωτικά scores είναι arithmetic means ανά encoder και metric. Η τελική παρουσίαση δεν συγκρίνει raw distances μεταξύ διαφορετικών κλιμάκων. Το overall table επιλέγει retrieval metric με υψηλότερη MRR και, σε ισοπαλία, Accuracy@1. Αν παραμένει ισοπαλία, αναφέρει όλες τις metrics. Αυτή η επιλογή αφορά μόνο retrieval· οι RAG scores παραμένουν Cosine Similarity.

## 3.11 Answer evaluation και ανθρώπινος έλεγχος

Κάθε generated answer συγκρίνεται με ένα reference answer. Η BLEU είναι sentence BLEU-4 με lowercase Treebank tokenization και smoothing method1. Οι ROUGE-1 και ROUGE-L αναφέρονται ως F1 με Porter stemming. Η METEOR υπολογίζεται με NLTK, stemming και WordNet 3.0 [15–17]. Τα final means υπολογίζονται στις successful απαντήσεις. Στο συγκεκριμένο run δεν υπάρχουν failed rows, επομένως κάθε mean βασίζεται σε 24 απαντήσεις.

Η ανθρώπινη αξιολόγηση έχει προετοιμαστεί για τις q02, q03, q06, q08, q09, q10, q11 και q17 σε όλα τα models, δηλαδή 24 εγγραφές. Περιλαμβάνει question, reference, context, generated answer και κενά correctness, relevance, groundedness, notes. Η κλίμακα είναι 1 πολύ κακό, 2 κακό, 3 μέτριο, 4 καλό, 5 πολύ καλό. Δεν έχουν συμπληρωθεί βαθμολογίες και δεν εξάγεται ανθρώπινο score.

## 3.12 Experimental setup και χρονόμετρα

Ο Πίνακας 3.2 συνοψίζει τις κοινές πειραματικές παραμέτρους και ο Πίνακας 3.3 τα ακριβή revisions.

**Πίνακας 3.2 — Κοινές πειραματικές παράμετροι.**

| Παράμετρος | Τιμή |
| --- | --- |
| Documents / chunks / questions | 12 / 24 / 24 |
| Γλώσσα | Αγγλικά |
| Chunk size / overlap | 80 / 20 λέξεις |
| Normalization | Unit-L2 για documents και queries, σε όλες τις metrics |
| Retrieval display Top-K | 5 διαφορετικά documents |
| MRR scope | Πλήρες ranking 12 documents |
| RAG Top-K | 3 chunks, χωρίς document deduplication |
| Retrieval metrics | Cosine Similarity, Euclidean Distance, Manhattan Distance |
| RAG metric | Cosine Similarity |
| Seed / CPU threads / batch size | 42 / 2 / 16 |
| LLM | Qwen/Qwen2.5-0.5B-Instruct, CPU float32 |
| Generation | Greedy, do_sample=false, num_beams=1, max_new_tokens=96 |
| Prompt input limit | 1536 tokens |
| API inference requests | 0 |

**Πίνακας 3.3 — Pinned revisions.**

| Checkpoint | Revision |
| --- | --- |
| sentence-transformers/all-MiniLM-L6-v2 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| sentence-transformers/all-mpnet-base-v2 | `e8c3b32edf5434bc2275fc9bab85f82640a19130` |
| sentence-transformers/all-distilroberta-v1 | `842eaed40bee4d61673a81c92d5689a8fed7a09f` |
| Qwen/Qwen2.5-0.5B-Instruct | `7ae557604adf67be50417f59c2c2f167def9a775` |

Το retrieval-only πείραμα χρησιμοποιεί ξεχωριστό process ανά encoder, ένα encoder warmup και ένα search warmup ανά metric. Ακολουθεί μία πλήρης διέλευση των queries. Δεν υπάρχουν repeated timing trials ή confidence intervals. Το RAG δεν έχει καταγεγραμμένο χωριστό generation warmup· οι μέσοι χρόνοι του αφορούν τις πραγματικές 24 ερωτήσεις ανά encoder.

Ο standalone retrieval χρόνος περιλαμβάνει FAISS search, μετατροπή αποτελεσμάτων και document deduplication, χωρίς query encoding. Ο RAG retrieval-stage χρόνος περιλαμβάνει query encoding, search, δημιουργία και καταγραφή context και document-level retrieval evaluation. Ο generation χρόνος καλύπτει την παραγωγή tokens και την αποκωδικοποίηση, αλλά εξαιρεί την προετοιμασία και το tokenization του prompt. Ο συνολικός RAG χρόνος περιλαμβάνει και αυτή την προετοιμασία, εξαιρώντας loading και answer scoring. Η φόρτωση encoders περιλαμβάνει runtime imports, ενώ ο καταγεγραμμένος LLM load timer ξεκινά μετά τα imports. Οι χρόνοι αυτοί έχουν διαφορετικά scopes και δεν συγκρίνονται ως ταυτόσημες λειτουργίες.

## 3.13 Hardware και software

Το καταγεγραμμένο περιβάλλον εκτέλεσης παρουσιάζεται στον Πίνακα 3.4.

**Πίνακας 3.4 — Πραγματικό περιβάλλον εκτέλεσης.**

| Στοιχείο | Καταγεγραμμένη τιμή |
| --- | --- |
| CPU | AMD Ryzen 9 7900 12-Core Processor |
| Logical CPUs | 24· χρησιμοποιούμενα CPU threads: 2 |
| Συνολική RAM | Περίπου 31,11 GiB, όπως αναφέρεται από το λειτουργικό |
| GPU | Δεν χρησιμοποιήθηκε· μοντέλο/μνήμη GPU δεν μετρήθηκαν |
| Platform | Windows-11-10.0.26200-SP0 |
| Python | 3.12.14 |
| PyTorch | 2.9.0+cpu |
| Sentence Transformers / Transformers | 5.1.2 / 4.57.1 |
| FAISS CPU / NumPy | 1.12.0 / 2.2.6 |
| NLTK / rouge-score | 3.9.2 / 0.1.2 |
| Matplotlib / psutil | 3.10.7 / 7.1.3 |
| WordNet | 3.0 |

Τα manifests και τα input snapshots καταγράφουν SHA-256 των documents, queries/references, prompt και configurations. Τα model revisions και το dependency lock μειώνουν τις πηγές μεταβολής. Δεν παρέχεται εγγύηση bit-identical outputs ή ίδιων timings σε διαφορετικό hardware. Οι μετρήσεις μνήμης είναι RSS snapshots process και όχι peak memory. Το κόστος ηλεκτρικής ενέργειας και η απόσβεση hardware δεν μετρήθηκαν.
