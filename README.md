# Sentence Embeddings Retrieval / RAG - Φάση 3

Python project για σύγκριση sentence embeddings στη σημασιολογική ανάκτηση ενός
RAG συστήματος. Επεκτείνει το baseline της πρώτης φάσης: κρατά το ίδιο corpus,
preprocessing, chunking και MiniLM, προσθέτοντας μοντέλα, μετρικές και αξιολόγηση.
Το retrieval-only αποτέλεσμα παραμένει σχετικά chunks/documents. Η φάση 3
προσθέτει το πλήρες local RAG που περιγράφεται στο section «RAG Pipeline».

## Pipeline και επιλογές

```text
12 JSON documents -> Unicode/whitespace cleanup -> 24 chunks (80 words, overlap 20)
  -> selected local Sentence Transformer -> unit-length embeddings -> flat FAISS
query -> same cleanup and encoder -> cosine / Euclidean / Manhattan -> ranked chunks

24 fixed labeled queries -> same chunks for every model
  -> rank all chunks -> keep each document's best-ranked chunk
  -> distinct-document ranking -> evaluation -> CSV + 3 plots
```

Χρησιμοποιούμε CPU, FAISS και το υπάρχον Sentence Transformers interface. Ο
καθαρισμός κάνει NFKC normalization και συμπτύσσει whitespace, διατηρώντας λέξεις,
στίξη και κεφαλαία. Το chunking παραμένει ακριβώς αυτό της πρώτης φάσης.
Κάθε chunk κρατά document ID και word offsets. Οι πραγματικοί tokenizer lengths
ελέγχονται για κάθε μοντέλο: υπερβολικά μεγάλο input απορρίπτεται, χωρίς σιωπηλό
truncation ή διαφορετικά chunk boundaries ανά μοντέλο.

## Μοντέλα

| CLI alias | Ακριβές μοντέλο | Διάσταση | Αιτιολόγηση |
| --- | --- | ---: | --- |
| `sbert` | `sentence-transformers/all-MiniLM-L6-v2` | 384 | Το υπάρχον μικρό baseline της πρώτης φάσης. |
| `mpnet` | `sentence-transformers/all-mpnet-base-v2` | 768 | Αντιπροσωπευτικό MPNet sentence encoder. |
| `roberta` | `sentence-transformers/all-distilroberta-v1` | 768 | Ελαφρύτερο RoBERTa-based sentence encoder μέσω DistilRoBERTa. |

Όλα είναι αγγλικά pretrained μοντέλα, εκτελούνται τοπικά και δεν χρειάζονται API key
ή χρέωση ανά query. Οι κατηγορίες δεν είναι αμοιβαία αποκλειόμενες: και τα τρία
φορτώνονται με Sentence Transformers· το alias `sbert` διατηρεί το αρχικό baseline.
Δεν χρησιμοποιούμε raw RoBERTa χωρίς sentence-level fine-tuning.

Σταθερά Hugging Face revisions:

- MiniLM: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- MPNet: `e8c3b32edf5434bc2275fc9bab85f82640a19130`
- DistilRoBERTa: `842eaed40bee4d61673a81c92d5689a8fed7a09f`

Το baseline name/revision παραμένει στο `config.json`, ενώ οι δύο νέες επιλογές
είναι στον μικρό κατάλογο `MODEL_SPECS` του `src/embeddings.py`. Το κοινό interface
έχει `encode(texts)` και `dimension`, μέσω της factory `create_embedder`.

Το **Universal Sentence Encoder αναβλήθηκε** στην παρούσα φάση. Η επίσημη
ενσωμάτωση χρησιμοποιεί TensorFlow και TensorFlow Hub, δηλαδή δεύτερο runtime με
επιπλέον εξαρτήσεις και ελέγχους συμβατότητας. Κρατάμε μία στοίβα PyTorch/Sentence
Transformers για την απλούστερη αξιόπιστη έκδοση, όπως επιτρέπει το αίτημα.
Το `--model use` δεν υποστηρίζεται και δεν αντικαθίσταται με άλλο μοντέλο που
παρουσιάζεται ως USE. OpenAI embeddings δεν προστέθηκαν.

## Μετρικές αναζήτησης

| Metric | FAISS index | Ερμηνεία score |
| --- | --- | --- |
| `cosine` | `IndexFlatIP` | Μεγαλύτερο = καλύτερο. |
| `euclidean` | `IndexFlatL2` | Μικρότερο = καλύτερο. Ο κώδικας παίρνει τετραγωνική ρίζα του squared L2 που επιστρέφει το FAISS. |
| `manhattan` | `IndexFlat(..., METRIC_L1)` | Μικρότερο = καλύτερο, άθροισμα απόλυτων διαφορών. |

Χρησιμοποιούμε **unit-L2 normalization σε όλες τις μετρικές** για κοινή συνθήκη.
Το cosine ισούται με inner product και η Euclidean κατάταξη είναι μαθηματικά
ισοδύναμη με την cosine: `L2² = 2 - 2*cosine`. Συνεπώς τα δύο rankings αναμένεται
να συμφωνούν, εκτός από ισοπαλίες/σφάλματα στρογγυλοποίησης. Δεν τα παρουσιάζουμε
ως ανεξάρτητες αποδείξεις βελτίωσης. Η Manhattan δεν έχει αυτή την ισοδυναμία.
Τα raw scores διαφορετικών metrics ή μοντέλων δεν συγκρίνονται σαν κοινή κλίμακα
και δεν είναι πιθανότητες ορθότητας.

## Installation

Προτεινόμενο περιβάλλον: **Python 3.12, 64-bit, Windows/Linux x86-64**.
Οι εντολές εκτελούνται μέσα στον φάκελο του project.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Στο υπάρχον project το `.venv` είναι ήδη έτοιμο. Μετά από αλλαγή requirements,
χρειάζεται μόνο η δεύτερη εντολή. Για το πλήρες snapshot των ελεγμένων εξαρτήσεων:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Δεν απαιτείται ενεργοποίηση του venv. Αν δεν υπάρχει Python στο PATH, χρησιμοποίησε
`py -3.12 -m venv .venv` εφόσον υπάρχει launcher ή εγκατέστησε Python 3.12 από
[python.org](https://www.python.org/downloads/). Το requirements χρησιμοποιεί το
επίσημο CPU wheel index του PyTorch. Για άλλη αρχιτεκτονική χρειάζεται κατάλληλο wheel.

Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Στις επόμενες εντολές Linux, αντικατάστησε το `.\.venv\Scripts\python.exe` με
`.venv/bin/python`. Internet χρειάζεται για installation και για την πρώτη λήψη
κάθε μοντέλου. Τα weights αποθηκεύονται στο `.cache/models/`. Μετά τη λήψη μπορούν
να χρησιμοποιηθούν χωρίς δίκτυο με `$env:HF_HUB_OFFLINE='1'` στο PowerShell.

## Ένα μοντέλο / ένα query

Το αρχικό command εξακολουθεί να λειτουργεί, με default `sbert` και `cosine`:

```powershell
.\.venv\Scripts\python.exe main.py --query "How does a language model use retrieved passages to answer a question?" --top-k 3
```

Επιλογή άλλου μοντέλου και μετρικής:

```powershell
.\.venv\Scripts\python.exe main.py --model mpnet --metric euclidean --query "What does a flat FAISS index do when searching document vectors?" --top-k 3
.\.venv\Scripts\python.exe main.py --model roberta --metric manhattan --query "Why should final evaluation questions be kept separate from development questions?"
```

Χωρίς `--query`, το πρόγραμμα ζητά ερώτηση στο terminal. Το `--rebuild` αναδημιουργεί
το επιλεγμένο index. Το `main.py` επιστρέφει **Top-K chunks**, οπότε μπορεί να υπάρχουν
πολλά chunks από το ίδιο document. Το default Top-K είναι 3.

Το αρχικό cosine/MiniLM index παραμένει στο `results/index/`. Τα άλλα CLI indexes
αποθηκεύονται χωριστά στο `results/model_indexes/<model>/<metric>/`. Το τελευταίο
query γράφεται στο `results/latest_search.json` και αντικαθιστά το προηγούμενο.
Signature, dimension και checksum ελέγχονται πριν από επαναχρησιμοποίηση.

Το πραγματικό παράδειγμα της πρώτης φάσης διατηρείται στο
`results/baseline_example.json`: `doc02::000` (0.6691), `doc02::001` (0.5190),
`doc10::000` (0.4677) για την πρώτη ερώτηση παραπάνω.

## Όλα τα experiments

```powershell
.\.venv\Scripts\python.exe run_experiments.py
```

Τρέχει **3 μοντέλα × 3 μετρικές × 24 κοινά queries**. Κάθε μοντέλο δημιουργεί μία
φορά τα ίδια document embeddings και μία φορά κάθε query embedding, τα οποία
χρησιμοποιούνται και στις τρεις μετρικές. Τα experiments δημιουργούν φρέσκα indexes
σε κάθε run για να μετρούν το embedding time, ανεξάρτητα από τα CLI caches.

Για μικρότερο run:

```powershell
.\.venv\Scripts\python.exe run_experiments.py --models sbert --metrics cosine
.\.venv\Scripts\python.exe run_experiments.py --models sbert mpnet --metrics cosine manhattan
```

Προαιρετικά: `--config path/to/config.json`, `--top-k 5` και
`--output-dir results/custom_run`. Στα experiments το Top-K αφορά **διαφορετικά
 documents** και πρέπει να είναι τουλάχιστον 5, επειδή αναφέρουμε Recall@5.
Τα K=1,3,5 της αξιολόγησης μένουν σταθερά· μεγαλύτερο `--top-k` αλλάζει μόνο πόσα
retrieved document IDs καταγράφονται στο συνοπτικό report ανά query.

## Evaluation metrics

Τα labels αφορούν documents. Ανακτούμε την πλήρη κατάταξη chunks και κρατάμε μόνο
την πρώτη εμφάνιση κάθε document, δηλαδή το καλύτερο chunk του. Έτσι το Top-3 δεν
καταναλώνεται από πολλαπλά chunks ενός document. Τα αποτελέσματα είναι μέσοι όροι
πάνω στα ίδια 24 queries:

- **Accuracy@1 / Hit Rate@1:** 1 αν το πρώτο document είναι σχετικό, αλλιώς 0.
- **Hit Rate@3:** 1 αν τουλάχιστον ένα από τα πρώτα 3 documents είναι σχετικό.
- **Recall@3:** σχετικά documents στα πρώτα 3 / όλα τα labeled σχετικά documents.
- **Recall@5:** ίδιος ορισμός στα πρώτα 5.
- **MRR:** μέσος όρος του `1 / rank` του πρώτου σχετικού document στην πλήρη
  document κατάταξη. Αν δεν υπάρχει σχετικό αποτέλεσμα, η συνεισφορά είναι 0.

Hit Rate και Recall δεν είναι γενικά ίδια: π.χ. με δύο σχετικά documents και ένα
στα Top-3, Hit@3=1 αλλά Recall@3=0.5. Τα `q08` και `q17` έχουν δύο relevance labels.
Με ένα μόνο σχετικό document οι δύο μετρικές συμπίπτουν.

## Χρόνοι και μνήμη

Κάθε μοντέλο τρέχει σε νέα Python διεργασία, με CPU, seed 42 και δύο threads,
ώστε η μνήμη του προηγούμενου encoder να μη συσσωρεύεται στο επόμενο. Υπάρχει ένα
encoder warmup και ένα search warmup ανά metric. Καταγράφονται:

- Model loading time, που περιλαμβάνει runtime imports και φόρτωση weights.
  Αν το μοντέλο δεν είναι cached, περιλαμβάνει και download· τέτοια runs δεν είναι
  κατάλληλα για σύγκριση model loading time με cached runs.
- Document embedding time, μετά το warmup και χωρίς model loading/index building.
- Mean query embedding time, με ένα query ανά encode, κοινό για τις τρεις μετρικές.
- Mean search time, με normalization/FAISS αναζήτηση και μετατροπή ranked chunks.
- Mean retrieval time, με επιπλέον document deduplication.
- Mean query time = query embedding + retrieval. Δεν περιλαμβάνει setup ή CSV writing.
- Embedding dimension, πραγματικό model input limit και process RSS σε τρία σημεία.

Το RSS είναι snapshot όλης της διεργασίας, **όχι peak RAM ή ακριβής μνήμη μόνο του
μοντέλου**. Οι χρόνοι είναι από μία διέλευση 24 queries σε μικρό corpus, χωρίς
στατιστική ανάλυση επαναλήψεων. Τα πολύ μικρά retrieval times είναι ιδιαίτερα
ευαίσθητα στον θόρυβο. Η κοινή query encoding μέτρηση εξηγεί γιατί οι χρόνοι των
μετρικών του ίδιου μοντέλου είναι σχεδόν ίδιοι.

## Αποτελέσματα και reproducibility

```text
results/
├── baseline_example.json
├── latest_search.json
├── index/                          # αρχικό baseline cache
├── model_indexes/                  # άλλα indexes του main.py
├── experiments/
│   ├── summary.csv                 # μία γραμμή ανά model/metric: 9 συνολικά
│   ├── per_query.csv               # μία γραμμή ανά query/model/metric: 216
│   ├── rankings.csv                # όλα τα document ranks/scores: 2592
│   ├── manifest.json               # parameters, fingerprints, versions, status
│   ├── chunks.json                 # τα κοινά chunk boundaries και κείμενα
│   ├── sbert.json / mpnet.json / roberta.json
│   └── indexes/<model>/<metric>/
└── plots/
    ├── retrieval_performance.png    # Accuracy@1, Recall@3 και MRR
    ├── embedding_time.png
    └── query_time.png
```

Τα CSV είναι UTF-8 με BOM για εύκολη εισαγωγή στο Excel. Scores των διαφορετικών
μετρικών καταγράφονται μαζί με metric και direction, χωρίς αριθμητική σύγκριση
μεταξύ τους. Το `summary.csv` περιλαμβάνει και Hit@3, Recall@5, model loading,
index build, query/retrieval timings και RSS.

Το manifest καταγράφει seed, threads, batch size, Top-K, μοντέλα/revisions, package
versions, σύστημα και SHA-256 των documents, queries και κοινών chunks. Ελέγχουμε
ότι κάθε worker χρησιμοποίησε τα ίδια fingerprints. Δεδομένα/preprocessing/chunking
δεν αλλάζουν ανά encoder. PyTorch χρησιμοποιεί deterministic operations.

Ένα run θεωρείται ολοκληρωμένο μόνο με `status: completed` στο manifest. Στο ίδιο
output directory τα reports αντικαθίστανται σε νέο run. Για να διατηρήσεις πολλά
runs, χρησιμοποίησε διαφορετικό `--output-dir`· τότε και τα plots αποθηκεύονται
στο `<output-dir>/plots/`. Αποτυχία μπορεί να αφήσει προηγούμενα reports: έλεγξε
πάντα το manifest status. Διαφορετικό hardware μπορεί να δώσει μικρές αριθμητικές
διαφορές ή διαφορετικούς χρόνους.

## Έλεγχοι

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Οι tests ελέγχουν data/config validation, labels, chunk boundaries, cosine/L2/L1
έναντι ανεξάρτητων υπολογισμών NumPy, πραγματική Euclidean αντί για squared L2,
score direction, FAISS save/load σε ελληνικό path, stale/corrupt caches,
document deduplication και τους ορισμούς Hit/Recall/MRR.

Μηνύματα για κενό query, μη έγκυρα IDs/config/Top-K ή υπερβολικό tokenizer length
οδηγούν σε exit code 1. Με αλλαγή dataset/model/config του CLI index, χρησιμοποίησε
`--rebuild`. Τα defaults `default_model`, `default_metric`, `queries_path` και
`experiment_top_k` ορίζονται στο config. Τα παλιά phase-1 configs εξακολουθούν να
φορτώνονται με τις αντίστοιχες προεπιλογές.

## Όρια και scope

Τα 12 documents είναι τα αρχικά χειροποίητα εκπαιδευτικά κείμενα. Οι 12 αρχικές
ερωτήσεις διατηρήθηκαν και προστέθηκαν άλλες 12 γνωρίζοντας το corpus. Αυτό είναι
**development/test-run dataset, όχι ανεξάρτητο held-out benchmark**. Υπάρχουν μόνο
12 υποψήφια documents και τα υψηλά Recall δεν τεκμηριώνουν γενική απόδοση.
Η χρήση αυτού του δείγματος μπορεί να αποκαλύψει errors και διαφορές κατάταξης,
αλλά δεν αρκεί για συμπέρασμα της τελικής πτυχιακής. Οι διαστάσεις, tokenizers και
όρια inputs είναι ιδιότητες των ίδιων των μοντέλων και διαφέρουν.

Η φάση 2 περιορίστηκε στην retrieval σύγκριση. Η φάση 3 παρακάτω προσθέτει
local generation και answer metrics. USE και OpenAI embeddings παραμένουν εκτός scope. Δεν προστέθηκαν web interface,
Docker, database server ή cloud infrastructure.

## Πηγές

- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)
- [DistilRoBERTa](https://huggingface.co/sentence-transformers/all-distilroberta-v1)
- [FAISS metrics](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
- [USE και TensorFlow Hub](https://www.tensorflow.org/hub/tutorials/semantic_similarity_with_tf_hub_universal_encoder)

## RAG Pipeline

Η φάση 3 επαναχρησιμοποιεί τα ίδια embedding models, dataset, 24 queries και
reference answers. Προσθέτει:

```text
question -> existing encoder -> FAISS retrieval -> first K chunks
  -> labeled context passages -> fixed prompt -> one local LLM -> generated answer
  -> BLEU / ROUGE-1 / ROUGE-L / METEOR + retrieval metrics + timings
```

Το retrieval-only `main.py` και το `run_experiments.py` εξακολουθούν να λειτουργούν.
Δεν άλλαξαν documents, queries, preprocessing, chunking, vector store ή embedding
models. Το `src/retrieval.py` απέκτησε μόνο helper για επαναχρησιμοποίηση των
phase-2 indexes και δημιουργία index όταν λείπει έγκυρο cache. Δεν προστέθηκε νέο
retrieval algorithm ή framework.

### Generation model και σταθερές ρυθμίσεις

Χρησιμοποιούμε **μόνο `Qwen/Qwen2.5-0.5B-Instruct`**, revision
`7ae557604adf67be50417f59c2c2f167def9a775`, μέσω των ήδη εγκατεστημένων Transformers.
Είναι μικρό instruction model, περίπου 0.49B παραμέτρων, για πρακτικό generation
σε CPU. Δεν χρειάζεται API key ή API χρέωση. Τα ίδια weights χρησιμοποιούνται για
όλα τα embedding/metric experiments· δεν κάνουμε σύγκριση LLMs.

Το `rag_config.json` ορίζει:

- Default Top-K = **3 chunks**.
- `max_new_tokens = 96` και έλεγχο `max_input_tokens = 1536`.
- `do_sample = false`, greedy decoding, ένα beam, χωρίς temperature sampling.
- CPU / float32. Το seed και τα CPU threads παραμένουν στο υπάρχον `config.json`.
- Το κοινό prompt αρχείο `prompts/rag_prompt.txt`.

Τα generation weights είναι περίπου 1 GB στη λήψη και float32 αντιστοιχεί σε
περίπου 2 GB μόνο για model parameters, με επιπλέον RAM για runtimes/encoder/KV
cache. Προτείνεται διαθέσιμη μνήμη αρκετών GB. Οι χρόνοι εξαρτώνται από τον CPU.

Το prompt είναι σταθερό:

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

Το Qwen chat template εφαρμόζεται στο ίδιο user message σε κάθε experiment.
Το manifest αποθηκεύει το ακριβές prompt, το hash του και το chat template.
Το prompt ζητά τεκμηριωμένες απαντήσεις, αλλά δεν εγγυάται ότι το μικρό LLM θα
τηρήσει τον περιορισμό ή το επιθυμητό μήκος.

### Context construction και index reuse

Ο context builder ενώνει μόνο τα πρώτα K retrieved chunks με δύο newlines,
προσθέτοντας το chunk ID ως label. Διατηρεί τη σειρά και δεν προσθέτει ολόκληρα
 documents, reference answers ή άλλα κείμενα. Επαναλαμβανόμενα documents παραμένουν
αν έχουν διαφορετικά chunks στα Top-K, σύμφωνα με το retrieval-only pipeline.
Υπερβολικά μεγάλο prompt απορρίπτεται αντί να κόβεται σιωπηλά ανά μοντέλο.

Πρώτα ελέγχεται το υπάρχον `results/experiments/indexes/<model>/<metric>/`.
Έγκυρο index φορτώνεται με ελέγχους dataset/model/chunks/checksum. Αν λείπει ή
είναι stale, χρησιμοποιείται ή δημιουργείται το `results/rag_indexes/<model>/<metric>/`.
Ο encoder φορτώνεται μία φορά ανά μοντέλο και τα document vectors μπορούν να
επαναχρησιμοποιηθούν από τα υπάρχοντα indexes για άλλη μετρική. Το LLM φορτώνεται
**μία φορά για όλο το RAG experiment**. Δεν χρησιμοποιούμε answer cache ώστε οι
generation times να αφορούν πραγματική παραγωγή σε κάθε συνδυασμό.

### Εγκατάσταση RAG resources

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_rag_resources.py
```

Η δεύτερη εντολή κατεβάζει μία φορά τα pinned Qwen weights και το WordNet για
METEOR στα `.cache/models/` και `.cache/nltk_data/`. Χρησιμοποιεί έναν download
worker για να αποφεύγει πρόβλημα των Windows με παράλληλο symlink detection.
Τα WordNet resources χρειάζονται για πραγματικό synonym matching του METEOR:
δεν αντικαθιστούμε τη μετρική με exact-match approximation όταν λείπουν.
Δεν απαιτούνται NLTK Punkt resources, επειδή χρησιμοποιούμε Treebank tokenization.

Στο παρόν project οι λήψεις έχουν ήδη ολοκληρωθεί. Για offline εκτέλεση:
`$env:HF_HUB_OFFLINE='1'`. Το μοντέλο χρησιμοποιείται τοπικά μετά τη λήψη.

### Μία RAG ερώτηση

```powershell
.\.venv\Scripts\python.exe run_rag.py --model mpnet --query "How does a language model use retrieved passages to answer a question?"
```

Υποστηρίζονται `--metric cosine|euclidean|manhattan`, `--top-k`, `--config` και
`--rag-config`. Χωρίς `--query` ζητείται ερώτηση στο terminal. Εμφανίζονται question,
retrieved chunks/scores, generated answer και χρόνοι retrieval/generation/total.
Το αποτέλεσμα αποθηκεύεται στο `results/latest_rag.json`, χωριστά από το παλιό
`latest_search.json`. Το generation time περιλαμβάνει model inference και decoding·
το total περιλαμβάνει και prompt/tokenizer overhead, χωρίς loading/setup ή scoring.

### Όλα τα RAG experiments

```powershell
.\.venv\Scripts\python.exe run_rag_experiments.py
```

Τρέχει τα 24 κοινά questions για 3 encoders × 3 retrieval metrics, δηλαδή **216
RAG περιπτώσεις**. Αυτό μπορεί να πάρει αρκετά λεπτά σε CPU. Για ελεγχόμενο μικρό run:

```powershell
.\.venv\Scripts\python.exe run_rag_experiments.py --question-ids q02 q08 q17
.\.venv\Scripts\python.exe run_rag_experiments.py --models sbert --metrics cosine --limit 3
```

Κάθε subset χρησιμοποιείται αυτούσιο σε όλα τα επιλεγμένα models/metrics.
Το `--top-k` αλλάζει κοινά το K του context. `--output-dir` διατηρεί ξεχωριστά runs.
Το μικρό test run της φάσης 3 χρησιμοποιεί `q02`, `q08`, `q17`: 27 περιπτώσεις συνολικά.
Η μεμονωμένη επίδειξη χρειάστηκε περίπου 5.7 s generation σε αυτόν τον υπολογιστή.

### Answer metrics και περιορισμοί

Όλες οι answer metrics έχουν κλίμακα 0–1 και συγκρίνονται με τα υπάρχοντα σύντομα
reference answers:

- **BLEU:** sentence BLEU-4 με lowercase Treebank tokens και method1 smoothing.
  Η summary τιμή είναι μέσος όρος sentence BLEU, όχι corpus BLEU. Βασίζεται κυρίως
  σε lexical n-gram precision/overlap και επηρεάζεται έντονα από σύντομες απαντήσεις.
- **ROUGE-1 / ROUGE-L:** αναφέρουμε F1 με Porter stemming μέσω `rouge-score`.
  Μετρούν unigram overlap και longest common subsequence. Η οικογένεια ROUGE
  συνδέεται με recall-oriented σύγκριση· εδώ το F1 συνδυάζει precision και recall.
- **METEOR:** NLTK υλοποίηση με exact/stem/WordNet synonym matching και fragmentation
  penalty. Είναι πιο ευέλικτο lexical matching, όχι πλήρης semantic αξιολόγηση.

Καμία μετρική δεν αποδεικνύει ότι η απάντηση είναι σωστή ή grounded. Σωστές
παραφράσεις μπορεί να έχουν χαμηλό score και λάθος απαντήσεις υψηλό overlap.
Μία μόνο reference ανά ερώτηση περιορίζει περαιτέρω την αξιολόγηση.

Τα document retrieval metrics Accuracy@1, Hit@3, Recall@3, Recall@5 και full-ranking
MRR χρησιμοποιούν την ίδια deduplication της φάσης 2. Η κατάταξη υπολογίζεται από
το ίδιο query embedding χωρίς δεύτερη ανάκτηση. Αυτές οι μετρικές αφορούν διαφορετικά
 documents και **δεν σημαίνουν ότι τρία διαφορετικά documents μπήκαν στο context**.
Το `context_document_recall` μετρά το fraction των labeled σχετικών documents που
εμφανίστηκαν στα πραγματικά Top-K chunks του context. Αυτό συνδέει πιο άμεσα την
τεκμηρίωση που έλαβε το LLM με την ποιότητα της απάντησής του.

### CSV, manual evaluation και plots

```text
results/
├── latest_rag.json
├── rag_indexes/                         # μόνο αν χρειάζεται νέο cache
├── rag_experiments/
│   ├── per_question.csv                 # retrieval + answer metrics στην ίδια γραμμή
│   ├── summary.csv                      # μέσοι όροι ανά encoder/metric
│   ├── manual_evaluation.csv
│   └── manifest.json
└── plots/
    ├── rag_rouge.png
    ├── rag_meteor.png
    ├── rag_retrieval_vs_quality.png     # μόνο όταν υπάρχει variation στο context recall
    └── rag_total_time.png
```

Τα per-question CSV περιέχουν question ID, question/reference, encoder/metric,
chunk IDs/text/scores, context, generated answer, status/error, BLEU/ROUGE/METEOR,
retrieval metrics και query/retrieval/generation/total timings. Αναφέρονται επίσης
prompt/output token counts και flag για το output length limit. Το CSV γράφεται
σταδιακά ώστε να διατηρούνται ολοκληρωμένες ερωτήσεις αν διακοπεί το run.

Στο subset `q02/q08/q17` το context document recall ήταν ίδιο σε όλους τους
συνδυασμούς. Επομένως δημιουργήθηκαν μόνο τρία γραφήματα: ROUGE-L, METEOR και
total time. Το scatter retrieval–quality παραλείπεται όταν δεν έχει variation στον
άξονα retrieval, και η απόφαση καταγράφεται στο manifest.

Το manual CSV έχει κενά correctness, relevance, groundedness και notes. Δεν
προσυμπληρώνουμε ανθρώπινες αξιολογήσεις. Προτεινόμενη κλίμακα:

| Πεδίο | 1 | 3 | 5 |
| --- | --- | --- | --- |
| Correctness | Λανθασμένο | Μερικώς σωστό | Σωστό και επαρκές ως προς το reference |
| Relevance | Δεν απαντά στο ερώτημα | Απαντά εν μέρει | Απαντά άμεσα στο ερώτημα |
| Groundedness | Μη υποστηριζόμενοι ισχυρισμοί | Μικτή τεκμηρίωση | Όλοι οι ουσιαστικοί ισχυρισμοί στηρίζονται στο context |

Τα 2 και 4 είναι ενδιάμεσες βαθμολογίες. Χρησιμοποίησε notes για συγκεκριμένα
λάθη και μη βαθμολογείς failed rows ως πραγματικές απαντήσεις. Αν υπάρχει ήδη
annotated manual CSV, νέο run γράφει νέο αρχείο με suffix χωρίς να σβήνει τις
βαθμολογίες· το ακριβές path αποθηκεύεται στο manifest.

### Errors και reproducibility

Το setup ελέγχει dataset, generation weights και WordNet. Αν αποτύχει κοινός
πόρος, το run αποτυγχάνει με σαφές μήνυμα. Αν αποτύχει μόνο μία ερώτηση ή ένας
retriever, καταγράφεται `status=error` και το experiment συνεχίζει. Σε generation
failure κρατάμε την ήδη ανακτημένη τεκμηρίωση. Τα αποτυχημένα cases έχουν κενές
metrics και δεν μετατρέπονται σε πλασματικά μηδενικά.

Οι μέσοι όροι υπολογίζονται μόνο σε successful rows, με successful/failed counts
ανά συνδυασμό. Με διαφορετικά failure sets χρειάζεται προσοχή στη σύγκριση.
Το manifest status είναι `completed`, `completed_with_errors` ή `failed`.
Δεν θεωρούμε παλιά CSV έγκυρα για νέο run χωρίς να ελέγξουμε το manifest.

Καταγράφονται dataset/query hashes, επιλεγμένα IDs, reference answers μέσω του
queries hash, prompt/chat template, LLM revision, generation parameters, Top-K,
CPU threads/seed, package versions και cache sources. Τα references χρησιμοποιούνται
μόνο στο scoring και δεν περνούν στο prompt. Greedy decoding και deterministic
PyTorch μειώνουν τη μεταβλητότητα, χωρίς εγγύηση bit-identical απαντήσεων σε κάθε
hardware. Η summary σύγκριση δεν αποδεικνύει αιτιότητα retrieval → answer quality.

### Έλεγχος φάσης 3 και scope

Πριν από οποιαδήποτε αλλαγή πέρασαν τα 21 προηγούμενα tests, το baseline και
όλοι οι retrieval συνδυασμοί. Με τη φάση 3 προστέθηκαν tests για context boundaries,
RAG/document evaluation, partial failures, answer metrics, index reuse και
διατήρηση manual ratings. Εκτέλεση:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Τα RAG metric tests χρειάζονται το WordNet από το resource setup. Δεν κατεβάζουν
LLM weights ή κάνουν πραγματικό generation μέσα στα unit tests.

Το μικρό Qwen μπορεί να υπεραπλουστεύσει, να παρανοήσει ποιο component κάνει
retrieval, να επαναλάβει κείμενο ή να αγνοήσει το ζητούμενο μήκος. Το prompt
μόνο του δεν εγγυάται abstention όταν λείπει τεκμηρίωση. Τα 24 development queries
και ιδιαίτερα το subset τριών ερωτήσεων δεν επιτρέπουν τελικά επιστημονικά
συμπεράσματα. Δεν αξιολογείται δεύτερο LLM ούτε έγινε fine-tuning.

Η φάση 3 σταματά εδώ: χωρίς API-based LLM, OpenAI embeddings, reranker, agents,
LangChain/LlamaIndex, UI, server, Docker ή cloud deployment.

Πηγές υλοποίησης:
[Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
[NLTK BLEU](https://www.nltk.org/api/nltk.translate.bleu_score.html),
[NLTK METEOR](https://www.nltk.org/api/nltk.translate.meteor_score.html),
[Google rouge-score](https://github.com/google-research/google-research/tree/master/rouge).

## Reproducing the Thesis Experiments

Το τελικό technical scope είναι κλειδωμένο. Χρησιμοποιούνται τα υπάρχοντα
MiniLM/SBERT, MPNet και DistilRoBERTa, FAISS και Qwen2.5-0.5B-Instruct.
Δεν προστέθηκε νέο μοντέλο, dataset, framework ή υπηρεσία.

### Installation και frozen setup

Python 3.12, Windows PowerShell, από τον φάκελο του project:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe prepare_rag_resources.py
```

Σε υπάρχον περιβάλλον δεν χρειάζεται επανεγκατάσταση. Το resource script
προετοιμάζει το κοινό LLM και το WordNet. Τα τρία embedding checkpoints
κατεβαίνουν στην πρώτη εκτέλεση των experiments, εφόσον λείπουν από `.cache/models`.
Χρειάζεται internet μόνο για resources που δεν έχουν αποθηκευτεί. Δεν χρειάζονται
API keys. Τα weights και caches δεν περιλαμβάνονται στο Git.

Το `final_experiment.json` κλειδώνει τα configs, τα μοντέλα/revisions και τα SHA-256
των δεδομένων, των references, του prompt και των dependency files. Κάθε run
κρατά πλήρη αντίγραφα αυτών των inputs, hashes και snapshots του πειραματικού
κώδικα, hardware/software metadata και ακριβές chat template. Αν αλλάξει frozen
input, το script σταματά: η αλλαγή πρέπει πρώτα να ελεγχθεί και να δηλωθεί ως
νέα έκδοση του setup. Δεν αλλάζουμε παραμέτρους ανά μοντέλο.

Dataset: 12 χειροποίητα αγγλικά documents, 24 chunks, οι ίδιες 24 ερωτήσεις
με reference answers και document relevance labels. Preprocessing NFKC/κενά,
chunks 80 λέξεων με overlap 20, seed 42, CPU threads 2, batch size 16.
Είναι μικρό development set, όχι ανεξάρτητο benchmark.

Retrieval: 3 models × cosine/Euclidean/Manhattan × 24 questions = 216 cases.
Αξιολόγηση σε διαφορετικά documents, με το καλύτερο chunk κάθε document.
RAG: 3 models × cosine × 24 questions = 72 answers. Κρατάμε cosine σταθερό
ώστε να αλλάζει μόνο ο encoder και χρησιμοποιούμε ακριβώς τα πρώτα 3 chunks
ως context, ακόμη κι αν προέρχονται από το ίδιο document. Το κοινό Qwen τρέχει
CPU float32, greedy, max_new_tokens 96, max_input_tokens 1536, ίδιο prompt.

### Εκτέλεση

```powershell
.\.venv\Scripts\python.exe run_final_experiments.py
```

Σε ενεργοποιημένο virtual environment αρκεί `python run_final_experiments.py`.
Η εντολή καλεί τα υπάρχοντα experiment scripts διαδοχικά και δημιουργεί
raw αποτελέσματα, summaries, plots και report. Δεν αντικαθιστά τις προηγούμενες CLIs.
Για offline εκτέλεση όταν όλα τα weights υπάρχουν ήδη:

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe run_final_experiments.py
```

Για επανέκδοση μόνο των πινάκων/γραφημάτων από αποθηκευμένο run:

```powershell
.\.venv\Scripts\python.exe run_final_experiments.py --report-only results/raw/<run-id>
```

Αντικατάστησε το `<run-id>` με τον φάκελο που αναφέρει το `results/summaries/latest_run.json`.

### Αποτελέσματα

```text
results/
  raw/<UTC-run-id>/
    setup.json, sanity_checks.json, retrieval.log, rag.log
    inputs/                    exact dataset/config/prompt/code snapshots
    retrieval/                 per_query.csv, rankings.csv, summary.csv, indexes
    rag/                       per_question.csv, summary.csv, full manual template
    final_artifacts/           archived tables/plots/report for this run
  summaries/                   latest summaries, run pointer, validation records
  tables/
    retrieval_summary.csv
    rag_summary.csv
    overall_comparison.csv
    models.md, retrieval.md, rag.md, execution_times.md, cost.md
  plots/                       seven final_*.png and matching PDF, final_plot_data.csv
  manual_evaluation.csv        fixed eight questions across all three models
  experiment_report.md
```

Νέο run δημιουργεί νέο raw φάκελο· δεν διαγράφει προηγούμενες εκτελέσεις.
Οι τελικοί πίνακες δείχνουν την τελευταία εκτέλεση, ενώ αντίγραφα παραμένουν
στο `final_artifacts` κάθε run. Προηγούμενα phase-2/phase-3 results παραμένουν
στους αρχικούς φακέλους τους. Annotated manual CSV προστατεύεται: γράφεται
νέο αρχείο με timestamp και το όνομά του δηλώνεται στο report.

### Metrics, χρόνοι και ερμηνεία

- Accuracy@1 / Hit@1: αν το πρώτο διαφορετικό document είναι labeled relevant.
- Recall@3 / Recall@5: ποσοστό των relevant documents στα πρώτα 3/5.
- MRR: μέσος αντίστροφος της πρώτης relevant θέσης σε ολόκληρο το ranking.
- BLEU: μέσο sentence BLEU-4, lowercase Treebank tokens, method1 smoothing.
- ROUGE-1 και ROUGE-L: F1 με Porter stemming.
- METEOR: NLTK, stemming και WordNet synonyms.

Οι quality scores είναι 0–1. BLEU/ROUGE/METEOR μετρούν κυρίως lexical overlap,
χωρίς να εγγυώνται semantic correctness ή grounding. Τα raw cosine scores
ταξινομούνται φθίνοντα, οι distances αύξοντα. Δεν συγκρίνουμε τους raw αριθμούς
μεταξύ διαφορετικών metrics. Όλα τα vectors είναι unit-L2: cosine και Euclidean
έχουν ισοδύναμη κατάταξη μαθηματικά (`d² = 2 − 2·cosine`).

Το overall table επιλέγει retrieval metric ανά model με MRR, έπειτα Accuracy@1,
και αναφέρει όλες τις ισοπαλίες. Τα RAG scores παραμένουν πάντα cosine και
δηλώνονται χωριστά. Δεν υπάρχει τεχνητό συνολικό score.

Στο retrieval summary, retrieval time περιλαμβάνει search/result conversion και
document deduplication, χωρίς query encoding. Στο RAG summary, retrieval time
περιλαμβάνει query encoding, search και context preparation. Generation time
μετρά model generation/decode, total RAG time την online ροή χωρίς loading ή
answer scoring. Encoder loading περιλαμβάνει runtime imports. Το LLM φορτώνεται
μία φορά για όλους τους encoders. Τα RSS snapshots δεν είναι peak RAM.

Μία deterministic accuracy εκτέλεση ανά model, με warmup. Οι μέσοι query χρόνοι
είναι πάνω στις 24 ερωτήσεις, όχι repeated-trial confidence intervals. Οι χρόνοι
εξαρτώνται από hardware, μήκος prompt/απάντησης και background load. Αν σε νέα
εκτέλεση παρατηρηθεί αστάθεια, χρειάζονται τρεις επαναλήψεις της ίδιας λειτουργίας
και ο μέσος τους, κρατώντας όλα τα trial αποτελέσματα. Δεν θεωρούμε μικρές χρονικές
διαφορές επιστημονικά αποδεδειγμένες. API cost 0, τοπικοί CPU/RAM πόροι· κόστος
ρεύματος και hardware: not measured.

Κάθε final run ελέγχει ίδια IDs/references/hashes, πληρότητα και μοναδικότητα
γραμμών, means από raw δεδομένα, relevance labels, κατεύθυνση scores, chunks,
context, finite metrics και πηγές plot data. Failed answers παραμένουν στα raw
με status/error· means μόνο στις successful, με εμφανή failure counts.
Token-cap flags δηλώνουν απαντήσεις που έφτασαν το output limit και χρειάζονται
ανθρώπινο έλεγχο για αποκοπή.

### Ανθρώπινη αξιολόγηση

Το final manual CSV περιέχει τις σταθερές q02/q03/q06/q08/q09/q10/q11/q17 για
όλα τα models (24 γραμμές). Καλύπτουν RAG, normalization, retrieval evaluation,
paraphrase search, evaluation leakage, lexical metrics, κόστος και cached indexes
με πολλαπλά relevant documents. Το subset
δεν επιλέγεται με βάση τα τελικά scores. Διαβάζουμε question, reference, context
και generated answer και συμπληρώνουμε τις κενές βαθμολογίες και notes.

| Βαθμός | Ερμηνεία |
| --- | --- |
| 1 | Πολύ κακό |
| 2 | Κακό |
| 3 | Μέτριο |
| 4 | Καλό |
| 5 | Πολύ καλό |

Correctness: ορθότητα και επάρκεια σε σχέση με το ζητούμενο/reference.
Relevance: πόσο άμεσα απαντά στο συγκεκριμένο ερώτημα.
Groundedness: αν κάθε ουσιαστικός ισχυρισμός στηρίζεται στο retrieved context.
Μην συμπληρώνεις scores για failed rows σαν να ήταν κανονικές απαντήσεις.
Το μικρό Qwen μπορεί να προσθέσει unsupported facts παρά τη σωστή ανάκτηση.

Το τεχνικό/πειραματικό μέρος σταματά εδώ. Δεν ξεκινά αυτόματα συγγραφή πτυχιακής.
