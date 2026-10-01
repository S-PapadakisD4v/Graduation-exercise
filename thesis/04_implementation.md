# Κεφάλαιο 4 — Υλοποίηση

## 4.1 Αρχιτεκτονική συστήματος

Η υλοποίηση οργανώνεται σε μικρά Python modules, με scripts γραμμής εντολών για retrieval, RAG και πειράματα. Δεν υπάρχει web interface, database server ή cloud υποδομή. Τα δεδομένα είναι JSON αρχεία, το FAISS index αποθηκεύεται τοπικά και τα αποτελέσματα παράγονται ως CSV, JSON, Markdown και υπάρχοντα plots. Η δομή διαχωρίζει την προετοιμασία της συλλογής από την επεξεργασία της ερώτησης [24].

Η πρώτη διαδρομή φορτώνει και κωδικοποιεί τα documents πριν από την αναζήτηση. Η δεύτερη κωδικοποιεί το query με τον ίδιο encoder και χρησιμοποιεί το index για retrieval. Στο RAG προστίθενται η δημιουργία context και η παραγωγή απάντησης. Τα reference answers συνδέονται μόνο με την αξιολόγηση, ώστε να μην αποτελούν πληροφορία εισόδου του generator.

**Σχήμα 4.1 — Βασική ροή του υλοποιημένου συστήματος.**

```mermaid
flowchart TD
    D[Dataset / Documents] --> P[Preprocessing]
    P --> C[Chunking]
    C --> E[Embedding Model]
    E --> I[FAISS Index]
    Q[Query] --> QP[Query Preprocessing]
    QP --> QE[Query Embedding με τον ίδιο encoder]
    I --> R[Retrieval]
    QE --> R
    R --> K[Top-3 Chunks / Context]
    K --> L[Κοινό LLM και Prompt]
    QP --> L
    L --> A[Answer]
    A --> V[Answer Evaluation]
    F[Reference Answers] --> V
    R --> RV[Document-level Retrieval Evaluation]
    G[Relevance Labels] --> RV
```

Το Σχήμα 4.1 διακρίνει τη ροή δεδομένων από τη ροή αξιολόγησης. Το query και η reference answer εισέρχονται σε διαφορετικά στάδια. Το γενικό Top-K του retrieval εξειδικεύεται σε Top-3 chunks στη συγκεκριμένη RAG εκτέλεση.

## 4.2 Δομή project

Η τεχνική δομή διατηρήθηκε από τις προηγούμενες φάσεις. Ο φάκελος `thesis` περιέχει το παρόν κείμενο και δεν συμμετέχει στους υπολογισμούς των experiments.

```text
data/                    documents.json, queries.json
prompts/                 rag_prompt.txt
src/                     μικρά modules του pipeline και reporting
tests/                   έλεγχοι δεδομένων, retrieval, RAG και ακεραιότητας
results/                 raw runs, summaries, tables, plots, report
thesis/                  κεφάλαια και βιβλιογραφία σε Markdown
main.py                  single-query retrieval
run_rag.py               single-query RAG
run_experiments.py       retrieval experiment matrix
run_rag_experiments.py   RAG experiments
run_final_experiments.py final orchestration και artifacts
config.json              retrieval/data settings
rag_config.json          generation settings
final_experiment.json    frozen setup και input hashes
```

Ο Πίνακας 4.1 παρουσιάζει τις αρμοδιότητες των modules του υπάρχοντος συστήματος.

**Πίνακας 4.1 — Αρμοδιότητες των βασικών modules.**

| Module | Αρμοδιότητα |
| --- | --- |
| `src/data_loader.py` | Φόρτωση documents/queries και έλεγχος πεδίων/labels |
| `src/preprocessing.py` | NFKC/whitespace καθαρισμός και word-window chunking |
| `src/embeddings.py` | Κατάλογος encoders, κοινό interface και normalized vectors |
| `src/vector_store.py` | Flat FAISS build/search, αποθήκευση και cache validation |
| `src/retrieval.py` | Query encoding, retrieval timings και retriever setup |
| `src/evaluation.py` | Document deduplication και ranking metrics |
| `src/generation.py` | Qwen loading, prompt/chat template και greedy generation |
| `src/rag.py` | Context, ενιαία ροή ερώτησης και partial error results |
| `src/answer_evaluation.py` | BLEU, ROUGE και METEOR |
| `src/plots.py`, `src/rag_plots.py` | Υπάρχοντα γραφήματα των experiment scripts |
| `src/final_reporting.py` | Έλεγχος raw rows, τελικοί πίνακες, επτά final plots και report |
| `src/config.py` | Έλεγχος configuration και επίλυση paths |

## 4.3 Data loading, preprocessing και chunking

Η φόρτωση απορρίπτει documents χωρίς έγκυρο ID ή μη κενό κείμενο. Τα query labels ελέγχονται έναντι των διαθέσιμων document IDs. Τα configurations ελέγχονται για θετικές τιμές batch size, Top-K και threads, καθώς και για overlap μικρότερο από το chunk size. Έτσι βασικά προβλήματα εισόδου εμφανίζονται πριν από το model inference.

Το chunking λειτουργεί πάνω στο καθαρισμένο κείμενο και διατηρεί offsets λέξεων. Τα σταθερά IDs επιτρέπουν τη σύνδεση των FAISS αποτελεσμάτων με το document προέλευσης και την αποθήκευση πλήρους retrieved context. Η πληροφορία αυτή είναι χρήσιμη για τον έλεγχο των generated answers, επειδή δείχνει ακριβώς ποια αποσπάσματα είχε διαθέσιμα το LLM.

## 4.4 Κοινό embedding interface

Η factory `create_embedder` δέχεται το configuration και ένα από τα τρία aliases. Το `SentenceEmbedder` παρέχει `encode(texts)` και `dimension`. Ο caller δεν χρειάζεται διαφορετική ροή για κάθε backbone. Τα pinned revisions δηλώνονται στο config του baseline και στον μικρό κατάλογο των δύο άλλων encoders.

Πριν από το encoding ελέγχονται μη κενές είσοδοι και tokenizer lengths. Τα embeddings επιστρέφονται ως NumPy float32 array με normalization. Ο encoder τίθεται σε evaluation mode, χρησιμοποιεί CPU και κοινά seeds. Το ίδιο instance κωδικοποιεί documents και queries του αντίστοιχου πειράματος. Δεν εφαρμόζεται ειδικό preprocessing ή διαφορετικό chunking ανά μοντέλο.

## 4.5 FAISS indexing και αποθήκευση

Το `VectorStore` ελέγχει dimensions, finite τιμές και μη μηδενικά norms πριν δημιουργήσει index. Η επιλογή Cosine Similarity/Euclidean Distance/Manhattan Distance αλλάζει τον τύπο αναζήτησης, διατηρώντας κοινά vectors. Η αποθήκευση περιλαμβάνει serialized FAISS bytes και JSON metadata με chunks, dimension, metric, signature και checksum.

Η byte serialization υποστηρίζει τοπικά Windows paths που περιέχουν ελληνικούς χαρακτήρες. Κατά το cache loading ελέγχονται dataset hash, revisions, chunk settings, normalization και index checksum. Αν η cache δεν ταιριάζει, η επαναχρησιμοποίηση απορρίπτεται. Στο τελικό RAG run τα manifests αναφέρουν επαναχρησιμοποίηση των έγκυρων Cosine Similarity indexes της προηγούμενης retrieval φάσης. Τα checks επιβεβαίωσαν συμφωνία με το νέο τελικό document ranking [24].

## 4.6 Semantic retrieval

Η `retrieve` καθαρίζει την ερώτηση, δημιουργεί query embedding και καλεί το FAISS search. Οι χρόνοι query encoding και search καταγράφονται χωριστά. Κάθε αποτέλεσμα συνοδεύεται από rank, metric, score και chunk metadata. Το score ερμηνεύεται ανά metric, ενώ η Euclidean Distance έξοδος εμφανίζεται μετά τη μετατροπή από squared L2.

Το retrieval experiment προσθέτει document deduplication και relevance scoring. Αυτή η λογική δεν αφαιρεί chunks από το context του RAG. Η ανεξάρτητη διαχείριση των δύο χρήσεων αποτρέπει τη σύγχυση document-level Recall@3 με την κάλυψη των τριών πραγματικών context chunks.

## 4.7 Context και RAG generation

Η `build_context` συνενώνει μόνο τα επιλεγμένα αποσπάσματα, με μορφή `[chunk_id] text`. Το `LocalGenerator` εφαρμόζει το κοινό prompt και το tokenizer chat template και ελέγχει το input budget πριν από την παραγωγή. Το output αποκωδικοποιείται χωρίς ειδικά tokens. Καταγράφονται απάντηση, prompt/output token counts, generation time και flag όταν το output φτάσει το token cap.

Η `run_rag_question` συνδέει retrieval, context και generation και, όταν υπάρχει evaluation item, προσθέτει metrics. Αν αποτύχει η παραγωγή ή το answer scoring, κρατά το ήδη διαθέσιμο partial result και σαφές error. Τα flags ορίου μήκους δεν αντιμετωπίζονται ως αυτόματη απόδειξη λανθασμένης απάντησης, αλλά παραμένουν ορατά για έλεγχο.

## 4.8 Evaluation scripts και results generation

Το `run_experiments.py` εκτελεί τους encoders διαδοχικά σε ξεχωριστά processes και παράγει retrieval summary, per-query rows και πλήρη rankings. Το `run_rag_experiments.py` φορτώνει έναν κοινό generator, επεξεργάζεται τις ίδιες ερωτήσεις για κάθε encoder και γράφει προοδευτικά τα per-question CSV. Τα CSV περιλαμβάνουν τα πραγματικά generated answers· δεν αντικαθίστανται από κείμενα που γράφονται για την παρουσίαση της πτυχιακής.

Το `run_final_experiments.py` καλεί τα δύο υπάρχοντα scripts με το frozen setup. Δημιουργεί νέο raw φάκελο, input/code snapshots και logs. Το reporting υπολογίζει και ελέγχει means, παράγει τους τρεις τελικούς CSV πίνακες, πέντε Markdown tables, επτά plots σε PNG/PDF και το `experiment_report.md`. Τα παλαιότερα raw runs διατηρούνται. Οι final summaries δείχνουν την τελευταία ολοκληρωμένη εκτέλεση.

## 4.9 Reproducibility και έλεγχοι

Η ενιαία εντολή τεχνικής αναπαραγωγής, από το project directory και με ενεργό virtual environment, είναι:

```powershell
python run_final_experiments.py
```

Η συγγραφική φάση δεν εκτέλεσε αυτή την εντολή. Χρησιμοποίησε τα ήδη αποθηκευμένα αποτελέσματα και read-only validation. Το σύστημα ελέγχει frozen input hashes, κοινά question sets, reference αντιστοίχιση, row counts, rankings, score directions και συμφωνία plot data με τις summaries. Κατά τον τελικό έλεγχο πέρασαν τα 36 υπάρχοντα unit tests. Χρησιμοποιούν μικρά τεχνητά vectors και προσομοιωμένους encoders/generators όπου χρειάζεται, χωρίς νέα inference πειράματα.

Στην τελική εκτέλεση υπήρχαν 216 retrieval rows και 72 successful RAG rows, χωρίς failures. Το manual CSV προστατεύει συμπληρωμένες βαθμολογίες από overwrite. Η αναπαραγωγιμότητα αφορά τόσο τη δυνατότητα επανάληψης της διαδικασίας όσο και την επαλήθευση κάθε πίνακα από τα raw αρχεία. Δεν μετατρέπει τις διαφορές χρόνου ενός run σε στατιστικά τεκμηριωμένο benchmark.
