# Αξιολόγηση διαφόρων μεθόδων ενσωμάτωσης προτάσεων (sentence embeddings) στη βελτίωση της σημασιολογικής ανάκτησης γνώσης σε εφαρμογές Retrieval-Augmented Generation (RAG)

Πτυχιακή εργασία

[TO BE COMPLETED: στοιχεία ιδρύματος και τμήματος, ονοματεπώνυμο συγγραφέα, επιβλέπων και επίσημος κανονισμός μορφοποίησης/βιβλιογραφίας.]

<a id="abstract-gr"></a>

## Περίληψη

Η επιλογή sentence embeddings επηρεάζει ποια αποσπάσματα ανακτώνται για μια ερώτηση και ποια πληροφορία διατίθεται σε ένα σύστημα Retrieval-Augmented Generation (RAG). Η παρούσα πτυχιακή εξετάζει αυτή την επίδραση μέσα από ένα απλό, τοπικά εκτελούμενο σύστημα, με κοινά δεδομένα και σταθερές παραμέτρους. Στόχος είναι η ελέγξιμη σύγκριση της ανάκτησης, της ποιότητας των παραγόμενων απαντήσεων και του χρόνου εκτέλεσης.

Συγκρίνονται τρία checkpoints της βιβλιοθήκης Sentence Transformers: το MiniLM (SBERT), `sentence-transformers/all-MiniLM-L6-v2`, το MPNet, `sentence-transformers/all-mpnet-base-v2`, και το DistilRoBERTa, `sentence-transformers/all-distilroberta-v1`. Το σύνολο δεδομένων περιλαμβάνει 12 αγγλικά κείμενα και 24 σταθερές ερωτήσεις με reference answers και document-level relevance labels. Μετά από βασική προεπεξεργασία, τα κείμενα χωρίζονται σε 24 chunks έως 80 λέξεων, με επικάλυψη 20 λέξεων. Τα embeddings κανονικοποιούνται σε μοναδιαίο μήκος και αποθηκεύονται σε εξαντλητικά FAISS indexes.

Η ανάκτηση εξετάζεται με Cosine Similarity, Euclidean Distance και Manhattan Distance, χρησιμοποιώντας Accuracy@1, Recall@3, Recall@5 και MRR στο πλήρες document ranking. Στο RAG διατηρούνται σταθερά η Cosine Similarity, τα τρία πρώτα chunks, το prompt και ο τοπικός generator `Qwen/Qwen2.5-0.5B-Instruct`, με greedy decoding. Οι 72 παραγόμενες απαντήσεις αξιολογούνται με μέσο sentence BLEU-4, ROUGE-1/ROUGE-L F1 και METEOR. Καταγράφονται επίσης χρόνοι κωδικοποίησης, ανάκτησης και παραγωγής.

Με Cosine Similarity, το DistilRoBERTa εμφανίζει την υψηλότερη Accuracy@1, 0.9167, και MRR, 0.9583. Η Euclidean Distance δίνει τις ίδιες μετρικές ανάκτησης λόγω της κοινής κανονικοποίησης. Στις απαντήσεις RAG, το MPNet έχει το υψηλότερο ROUGE-L F1, 0.2369, ενώ το DistilRoBERTa την υψηλότερη METEOR, 0.3295. Το MiniLM (SBERT) απαιτεί τον μικρότερο μετρημένο χρόνο δημιουργίας των 24 chunk embeddings, 0.2486 δευτερόλεπτα.

Τα αποτελέσματα αναδεικνύουν διαφορετικούς συμβιβασμούς ανά κριτήριο, χωρίς έναν γενικά ανώτερο encoder. Η υψηλότερη απόδοση ανάκτησης δεν συνοδεύεται ομοιόμορφα από υψηλότερες μετρικές απάντησης. Τα συμπεράσματα περιορίζονται στο μικρό σύνολο ανάπτυξης και στη συγκεκριμένη εκτέλεση σε CPU. Δεν υπάρχει ανεξάρτητο held-out benchmark, στατιστικός έλεγχος ή συμπληρωμένη ανθρώπινη αξιολόγηση. Οι αυτόματες μετρικές δεν αποδεικνύουν την ορθότητα ή την τεκμηρίωση κάθε απάντησης.

**Λέξεις-κλειδιά:** Retrieval-Augmented Generation (RAG), sentence embeddings, semantic retrieval, Sentence Transformers, FAISS, semantic similarity, αξιολόγηση ανάκτησης.

<a id="abstract-en"></a>

## Abstract

The choice of sentence embeddings affects which passages are retrieved for a question and which information becomes available to a Retrieval-Augmented Generation (RAG) system. This thesis investigates that effect using a simple system that runs locally, with shared data and fixed settings. Its aim is to provide a transparent comparison of retrieval performance, generated-answer quality, and execution time.

Three Sentence Transformers checkpoints are compared: MiniLM (SBERT), `sentence-transformers/all-MiniLM-L6-v2`; MPNet, `sentence-transformers/all-mpnet-base-v2`; and DistilRoBERTa, `sentence-transformers/all-distilroberta-v1`. The dataset comprises 12 English documents and 24 fixed questions with reference answers and document-level relevance labels. Following basic preprocessing, the documents are divided into 24 chunks of up to 80 words, with a 20-word overlap. Embeddings are normalized to unit length and stored in exhaustive FAISS indexes.

Retrieval is assessed using Cosine Similarity, Euclidean Distance, and Manhattan Distance, with Accuracy@1, Recall@3, Recall@5, and MRR over the complete document ranking. The RAG comparison keeps Cosine Similarity, the first three chunks, the prompt, and the local `Qwen/Qwen2.5-0.5B-Instruct` generator fixed, using greedy decoding. The 72 generated answers are evaluated through mean sentence BLEU-4, ROUGE-1/ROUGE-L F1, and METEOR. Encoding, retrieval, and generation times are also recorded.

With Cosine Similarity, DistilRoBERTa achieves the highest Accuracy@1, 0.9167, and MRR, 0.9583. Euclidean Distance produces identical retrieval metrics because of the shared normalization. For RAG answers, MPNet obtains the highest ROUGE-L F1, 0.2369, whereas DistilRoBERTa achieves the highest METEOR, 0.3295. MiniLM (SBERT) has the lowest measured encoding time for the 24 chunks, at 0.2486 seconds.

The findings reveal different trade-offs across criteria rather than a universally superior encoder. Better retrieval performance does not consistently translate into higher answer scores. These conclusions are limited to the small development set and the recorded CPU run. There is no independent held-out benchmark, statistical testing, or completed human evaluation. Automatic metrics do not establish the correctness or grounding of every answer.

**Keywords:** Retrieval-Augmented Generation (RAG), sentence embeddings, semantic retrieval, Sentence Transformers, FAISS, semantic similarity, retrieval evaluation.

<a id="contents"></a>
## Πίνακας περιεχομένων

Η σελιδαρίθμηση θα προστεθεί κατά τη μετατροπή στο επίσημο πανεπιστημιακό πρότυπο.

- [Περίληψη](#abstract-gr)
- [Abstract](#abstract-en)
- [Κατάλογος πινάκων](#tables)
- [Κατάλογος σχημάτων](#figures)
- [Κεφάλαιο 1 — Εισαγωγή](#chapter-1)
  - [1.1 Αντικείμενο της εργασίας](#section-1-1)
  - [1.2 Σημασία της σημασιολογικής ανάκτησης](#section-1-2)
  - [1.3 Retrieval-Augmented Generation](#section-1-3)
  - [1.4 Στόχος και συνεισφορά της πτυχιακής](#section-1-4)
  - [1.5 Ερευνητικά ερωτήματα](#section-1-5)
  - [1.6 Δομή της εργασίας](#section-1-6)
- [Κεφάλαιο 2 — Θεωρητικό υπόβαθρο](#chapter-2)
  - [2.1 Επεξεργασία φυσικής γλώσσας](#section-2-1)
  - [2.2 Διανυσματικές αναπαραστάσεις κειμένου](#section-2-2)
  - [2.3 Word embeddings και sentence embeddings](#section-2-3)
  - [2.4 Transformers και BERT](#section-2-4)
  - [2.5 Sentence-BERT και Sentence Transformers](#section-2-5)
  - [2.6 Τα μοντέλα που χρησιμοποιήθηκαν](#section-2-6)
  - [2.7 Σημασιολογική ομοιότητα και αναζήτηση](#section-2-7)
  - [2.8 Cosine Similarity similarity](#section-2-8)
  - [2.9 Euclidean Distance distance](#section-2-9)
  - [2.10 Manhattan Distance distance](#section-2-10)
  - [2.11 Vector indexing και FAISS](#section-2-11)
  - [2.12 RAG και ρόλος του context](#section-2-12)
  - [2.13 Retrieval metrics](#section-2-13)
  - [2.14 BLEU, ROUGE και METEOR](#section-2-14)
  - [2.15 Συναφής βιβλιογραφία του θέματος](#section-2-15)
- [Κεφάλαιο 3 — Μεθοδολογία](#chapter-3)
  - [3.1 Ερευνητική προσέγγιση](#section-3-1)
  - [3.2 Dataset](#section-3-2)
  - [3.3 Προεπεξεργασία](#section-3-3)
  - [3.4 Chunking](#section-3-4)
  - [3.5 Embedding models](#section-3-5)
  - [3.6 Vector indexing](#section-3-6)
  - [3.7 Retrieval pipeline](#section-3-7)
  - [3.8 RAG pipeline](#section-3-8)
  - [3.9 Evaluation dataset](#section-3-9)
  - [3.10 Retrieval evaluation](#section-3-10)
  - [3.11 Answer evaluation και ανθρώπινος έλεγχος](#section-3-11)
  - [3.12 Experimental setup και χρονόμετρα](#section-3-12)
  - [3.13 Hardware και software](#section-3-13)
- [Κεφάλαιο 4 — Υλοποίηση](#chapter-4)
  - [4.1 Αρχιτεκτονική συστήματος](#section-4-1)
  - [4.2 Δομή project](#section-4-2)
  - [4.3 Data loading, preprocessing και chunking](#section-4-3)
  - [4.4 Κοινό embedding interface](#section-4-4)
  - [4.5 FAISS indexing και αποθήκευση](#section-4-5)
  - [4.6 Semantic retrieval](#section-4-6)
  - [4.7 Context και RAG generation](#section-4-7)
  - [4.8 Evaluation scripts και results generation](#section-4-8)
  - [4.9 Reproducibility και έλεγχοι](#section-4-9)
- [Κεφάλαιο 5 — Πειραματικά αποτελέσματα](#chapter-5)
  - [5.1 Πειραματικές συνθήκες](#section-5-1)
  - [5.2 Retrieval results](#section-5-2)
  - [5.3 Σύγκριση embedding models με Cosine Similarity](#section-5-3)
  - [5.4 Σύγκριση distance metrics](#section-5-4)
  - [5.5 RAG answer evaluation](#section-5-5)
  - [5.6 Performance και execution time](#section-5-6)
  - [5.7 Κόστος και συνδυαστική παρουσίαση](#section-5-7)
  - [5.8 Ανθρώπινη αξιολόγηση και περιπτώσεις ορίου](#section-5-8)
- [Κεφάλαιο 6 — Συζήτηση](#chapter-6)
  - [6.1 Σύνδεση με τα ερευνητικά ερωτήματα](#section-6-1)
  - [6.2 Retrieval performance και διαφορές encoders — RQ1](#section-6-2)
  - [6.3 Επίδραση similarity/distance metric — RQ2](#section-6-3)
  - [6.4 Retrieval και ποιότητα RAG απάντησης — RQ3](#section-6-4)
  - [6.5 Ποιότητα, χρόνος και πόροι — RQ4](#section-6-5)
  - [6.6 Περιορισμοί και απειλές εγκυρότητας](#section-6-6)
- [Κεφάλαιο 7 — Συμπεράσματα](#chapter-7)
  - [7.1 Αντικείμενο και υλοποίηση](#section-7-1)
  - [7.2 Απαντήσεις στα ερευνητικά ερωτήματα](#section-7-2)
  - [7.3 Περιορισμοί των συμπερασμάτων](#section-7-3)
  - [7.4 Πιθανή μελλοντική εργασία](#section-7-4)
- [Βιβλιογραφία](#bibliography)
  - [Ερευνητικές εργασίες και επίσημη τεκμηρίωση](#bibliography-external)
  - [Εσωτερικό πειραματικό τεκμήριο](#bibliography-internal)

<a id="tables"></a>

## Κατάλογος πινάκων

- [Πίνακας 3.1 — Embedding models και πραγματικά χαρακτηριστικά.](#table-3-1)
- [Πίνακας 3.2 — Κοινές πειραματικές παράμετροι.](#table-3-2)
- [Πίνακας 3.3 — Pinned revisions.](#table-3-3)
- [Πίνακας 3.4 — Πραγματικό περιβάλλον εκτέλεσης.](#table-3-4)
- [Πίνακας 4.1 — Αρμοδιότητες των βασικών modules.](#table-4-1)
- [Πίνακας 5.1 — Document-level retrieval performance σε όλους τους συνδυασμούς.](#table-5-1)
- [Πίνακας 5.2 — Μέσοι answer scores, με ίδιο LLM, Cosine Similarity και Top-3 chunks.](#table-5-2)
- [Πίνακας 5.3 — Χρόνοι εκτέλεσης και καταγεγραμμένο RSS.](#table-5-3)
- [Πίνακας 5.4 — Διαθέσιμα στοιχεία κόστους.](#table-5-4)
- [Πίνακας 5.5 — Overall comparison χωρίς ενιαίο συνολικό score.](#table-5-5)
- [Πίνακας 6.1 — Κύριοι περιορισμοί και επίδραση στην ερμηνεία.](#table-6-1)

<a id="figures"></a>

## Κατάλογος σχημάτων

- [Σχήμα 4.1 — Βασική ροή του υλοποιημένου συστήματος.](#figure-4-1)
- [Σχήμα 5.1 — Accuracy@1 ανά embedding model, με Cosine Similarity.](#figure-5-1)
- [Σχήμα 5.2 — MRR ανά embedding model, με Cosine Similarity.](#figure-5-2)
- [Σχήμα 5.3 — MRR ανά encoder και distance/similarity metric.](#figure-5-3)
- [Σχήμα 5.4 — Μέσο ROUGE-L F1 των RAG απαντήσεων.](#figure-5-4)
- [Σχήμα 5.5 — Μέσο METEOR των RAG απαντήσεων.](#figure-5-5)
- [Σχήμα 5.6 — Χρόνος δημιουργίας embeddings για τα 24 chunks.](#figure-5-6)
- [Σχήμα 5.7 — Μέσος συνολικός χρόνος RAG ανά ερώτηση.](#figure-5-7)

<a id="chapter-1"></a>

## Κεφάλαιο 1 — Εισαγωγή

<a id="section-1-1"></a>

### 1.1 Αντικείμενο της εργασίας

Η Επεξεργασία Φυσικής Γλώσσας, γνωστή ως Natural Language Processing (NLP), εξετάζει τρόπους με τους οποίους οι υπολογιστές μπορούν να επεξεργάζονται ανθρώπινο λόγο. Οι εφαρμογές της περιλαμβάνουν την αναζήτηση πληροφοριών, την ταξινόμηση κειμένων, τη μετάφραση, την περίληψη και την απάντηση ερωτήσεων. Κοινή απαίτηση αυτών των εφαρμογών είναι η μετατροπή του κειμένου σε μορφή που επιτρέπει υπολογισμούς και συγκρίσεις. Στην παρούσα εργασία το ενδιαφέρον επικεντρώνεται στην ανάκτηση σχετικών πληροφοριών από μια συλλογή κειμένων και στην αξιοποίησή τους για την παραγωγή απάντησης.

Η ανάγκη αυτή εμφανίζεται όταν ένας χρήστης γνωρίζει τι αναζητά, αλλά δεν γνωρίζει πώς ακριβώς έχει διατυπωθεί η πληροφορία στα διαθέσιμα έγγραφα. Μια ερώτηση μπορεί να χρησιμοποιεί διαφορετικές λέξεις από το κείμενο που περιέχει την απάντηση. Η αποτελεσματική αναζήτηση απαιτεί επομένως έναν τρόπο σύνδεσης της ερώτησης με το περιεχόμενο των εγγράφων, πέρα από την απλή παρουσία κοινών όρων. Τα sentence embeddings παρέχουν μια αριθμητική αναπαράσταση προτάσεων ή σύντομων αποσπασμάτων, κατάλληλη για τέτοιες συγκρίσεις [4, 22].

Ο τίτλος της εργασίας αναφέρεται στην αξιολόγηση διαφορετικών μεθόδων ενσωμάτωσης προτάσεων για τη σημασιολογική ανάκτηση γνώσης σε εφαρμογές Retrieval-Augmented Generation (RAG). Η διερεύνηση πραγματοποιείται με ένα μικρό, πλήρως υλοποιημένο σύστημα Python. Συγκρίνονται τρεις υπάρχοντες sentence encoders, τρεις μετρικές ομοιότητας ή απόστασης και οι απαντήσεις που παράγει ένα κοινό γλωσσικό μοντέλο. Η εργασία δεν προτείνει νέα αρχιτεκτονική μηχανικής μάθησης. Εξετάζει πρακτικά πώς διαφορετικές διαθέσιμες αναπαραστάσεις επηρεάζουν μια σταθερή διαδικασία ανάκτησης και παραγωγής.

<a id="section-1-2"></a>

### 1.2 Σημασία της σημασιολογικής ανάκτησης

Η αναζήτηση με λέξεις-κλειδιά είναι χρήσιμη όταν το ζητούμενο περιλαμβάνει συγκεκριμένους όρους, ονόματα ή αναγνωριστικά. Ωστόσο, η σχετικότητα ενός κειμένου δεν εξαρτάται μόνο από την ακριβή επανάληψη των λέξεων της ερώτησης. Διαφορετικές διατυπώσεις μπορεί να περιγράφουν την ίδια έννοια, ενώ δύο κείμενα με πολλές κοινές λέξεις μπορεί να αναφέρονται σε διαφορετικά γεγονότα. Η σημασιολογική αναζήτηση επιδιώκει να εντοπίζει τέτοιες σχέσεις μέσω αναπαραστάσεων του νοήματος [22].

Στην προσέγγιση των sentence embeddings, κάθε ερώτηση και κάθε απόσπασμα αντιστοιχίζεται σε ένα διάνυσμα σταθερής διάστασης. Η αναζήτηση οργανώνεται ως σύγκριση του διανύσματος της ερώτησης με τα διανύσματα των αποσπασμάτων. Με βάση μια μετρική, τα αποσπάσματα κατατάσσονται από το περισσότερο στο λιγότερο κοντινό. Αυτή η διαδικασία επιτρέπει την προϋπολογισμένη αναπαράσταση της συλλογής και την επαναχρησιμοποίησή της για πολλές ερωτήσεις [22].

Η αριθμητική εγγύτητα δεν ταυτίζεται αυτομάτως με την καταλληλότητα της πληροφορίας. Ένα απόσπασμα μπορεί να βρίσκεται κοντά στην ερώτηση επειδή μοιράζεται το γενικό θέμα της, χωρίς να περιέχει την απαιτούμενη απάντηση. Για τον λόγο αυτό η αξιολόγηση χρειάζεται συγκεκριμένες ερωτήσεις και προκαθορισμένες ενδείξεις σχετικότητας. Ένα υψηλό similarity score, από μόνο του, δεν αποδεικνύει ότι ανακτήθηκε το σωστό document. Στην εργασία χρησιμοποιούνται document relevance labels και μετρικές κατάταξης για να ελεγχθεί αυτή η διάκριση.

Η επιλογή του embedding model επηρεάζει τον χώρο στον οποίο γίνονται οι συγκρίσεις. Διαφορετικά checkpoints έχουν διαφορετικό υπόβαθρο εκπαίδευσης, αρχιτεκτονική και διάσταση εξόδου [6–8]. Επομένως, η ίδια ερώτηση μπορεί να οδηγεί σε διαφορετική κατάταξη αποσπασμάτων. Παράλληλα, η δημιουργία embeddings έχει υπολογιστικό κόστος. Για μια τοπική εφαρμογή χρειάζεται να εξετάζεται τόσο η σχετικότητα των αποτελεσμάτων όσο και ο χρόνος που απαιτεί η διαδικασία.

<a id="section-1-3"></a>

### 1.3 Retrieval-Augmented Generation

Η προσέγγιση RAG συνδέει την ανάκτηση πληροφορίας με την παραγωγή κειμένου από ένα γλωσσικό μοντέλο. Ο retriever αναζητά σχετικό περιεχόμενο σε μια εξωτερική συλλογή. Τα επιλεγμένα αποσπάσματα δίνονται στο μοντέλο μαζί με την ερώτηση, ώστε η απάντηση να μπορεί να αξιοποιήσει αυτή την τεκμηρίωση. Η αρχική ερευνητική εργασία για το RAG συνδυάζει παραμετρική γνώση και ανακτώμενη μη παραμετρική μνήμη σε μια εκπαιδεύσιμη αρχιτεκτονική [11]. Το παρόν project χρησιμοποιεί μια απλούστερη εφαρμογή της βασικής ιδέας, χωρίς κοινή εκπαίδευση retriever και generator.

Σε ένα τέτοιο σύστημα η ανάκτηση και η παραγωγή αποτελούν διαφορετικά στάδια. Αν η ανάκτηση παραλείψει την απαραίτητη πληροφορία, ο generator δεν την έχει διαθέσιμη στο context. Αν η ανάκτηση είναι σωστή, η τελική απάντηση εξακολουθεί να εξαρτάται από το αν το μοντέλο κατανοεί και χρησιμοποιεί κατάλληλα το context. Έτσι, ένα επιτυχές retrieval αποτέλεσμα δεν αρκεί ως πλήρης αξιολόγηση του συστήματος. Χρειάζεται να εξεταστούν χωριστά τα ανακτημένα documents και το παραγόμενο κείμενο.

Η παρούσα εργασία διατηρεί ίδιο το γλωσσικό μοντέλο, το prompt και τον αριθμό των chunks που δίνονται ως context. Η κύρια σύγκριση RAG κρατά επίσης σταθερή τη μετρική Cosine Similarity. Με αυτόν τον σχεδιασμό μεταβάλλεται ο sentence encoder, ενώ οι υπόλοιπες βασικές συνθήκες παραμένουν κοινές. Δεν επιχειρείται σύγκριση πολλών γλωσσικών μοντέλων ή σύνθετων στρατηγικών δημιουργίας prompt.

<a id="section-1-4"></a>

### 1.4 Στόχος και συνεισφορά της πτυχιακής

Στόχος είναι μια κατανοητή και αναπαραγώγιμη σύγκριση των `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2` και `sentence-transformers/all-distilroberta-v1`. Και τα τρία checkpoints χρησιμοποιούνται μέσω της βιβλιοθήκης Sentence Transformers. Το πρώτο διατηρεί το alias `sbert` από το baseline του project, αλλά δεν αντιπροσωπεύει αποκλειστικά όλη την κατηγορία Sentence-BERT. Τα άλλα δύο χρησιμοποιούν τα aliases `mpnet` και `roberta`. Η σύγκριση αφορά συγκεκριμένα έτοιμα μοντέλα και όχι απομονωμένη αξιολόγηση ολόκληρων οικογενειών αρχιτεκτονικών.

Το πειραματικό σύνολο περιλαμβάνει 12 σύντομα αγγλικά documents και 24 σταθερές ερωτήσεις με reference answers και relevance labels. Τα ίδια δεδομένα υποβάλλονται σε κοινή προεπεξεργασία και chunking. Η ανάκτηση εξετάζεται με Cosine Similarity, Euclidean Distance και Manhattan Distance, ενώ οι τελικές απαντήσεις παράγονται από το ίδιο τοπικό `Qwen/Qwen2.5-0.5B-Instruct`. Οι τιμές και οι ρυθμίσεις προέρχονται από τα πραγματικά αρχεία του ολοκληρωμένου project [24].

Η βασική συνεισφορά είναι ο συνδυασμός μιας απλής υλοποίησης με σαφές πρωτόκολλο σύγκρισης. Περιλαμβάνει modular κώδικα, αποθήκευση αποτελεσμάτων ανά ερώτηση, καταγραφή των εκδόσεων των μοντέλων και έλεγχο των συγκεντρωτικών πινάκων έναντι των raw δεδομένων. Η αξιολόγηση καλύπτει την ανάκτηση, τη lexical ομοιότητα των απαντήσεων με τα references και παρατηρούμενους χρόνους εκτέλεσης. Υπάρχει επίσης προετοιμασμένο φύλλο ανθρώπινης αξιολόγησης, το οποίο δεν έχει ακόμη συμπληρωθεί.

Η έκταση του project παραμένει κατάλληλη για προπτυχιακή εργασία. Δεν χρησιμοποιούνται υπηρεσίες API, ξεχωριστός database server ή web interface. Το μικρό σύνολο δεδομένων επιτρέπει τον έλεγχο της ροής από άκρη σε άκρη και τη μελέτη επιμέρους περιπτώσεων. Ταυτόχρονα, περιορίζει τη γενίκευση των συμπερασμάτων. Η συνεισφορά αφορά κυρίως μια τεκμηριωμένη πρακτική μελέτη και όχι την απόδειξη ότι ένα μοντέλο υπερέχει σε κάθε εφαρμογή RAG.

<a id="section-1-5"></a>

### 1.5 Ερευνητικά ερωτήματα

Η μελέτη οργανώνεται γύρω από τέσσερα ερωτήματα που μπορούν να εξεταστούν με τα ήδη διαθέσιμα πειράματα:

1. **RQ1:** Πώς διαφέρουν τα τρία sentence embedding models ως προς την απόδοση σημασιολογικής ανάκτησης στο συγκεκριμένο evaluation set;
2. **RQ2:** Πώς μεταβάλλονται τα retrieval αποτελέσματα με Cosine Similarity, Euclidean Distance και Manhattan Distance, όταν όλα τα vectors έχουν unit-L2 normalization;
3. **RQ3:** Συνοδεύεται η υψηλότερη απόδοση retrieval από υψηλότερη lexical ποιότητα των RAG απαντήσεων, με ίδιο LLM, prompt και Top-3 chunks;
4. **RQ4:** Ποιοι παρατηρούμενοι συμβιβασμοί εμφανίζονται μεταξύ ποιότητας, χρόνου εκτέλεσης και καταγεγραμμένων τοπικών πόρων;

Το RQ1 απαντάται με Accuracy@1, Recall@3, Recall@5 και MRR. Το RQ2 εξετάζει τις ίδιες μετρικές κατάταξης για κάθε απόσταση, χωρίς άμεση σύγκριση των raw similarity scores. Το RQ3 βασίζεται σε BLEU, ROUGE-1, ROUGE-L και METEOR, σε συνδυασμό με τα retrieval αποτελέσματα. Εξετάζεται περιγραφικά: δεν υπολογίζεται αιτιώδης σχέση ή στατιστική συσχέτιση. Το RQ4 χρησιμοποιεί χρονόμετρα και διαθέσιμα process memory snapshots, χωρίς να τα μετατρέπει σε αυθαίρετο συνολικό score.

<a id="section-1-6"></a>

### 1.6 Δομή της εργασίας

Το Κεφάλαιο 2 παρουσιάζει το απαραίτητο θεωρητικό υπόβαθρο για αναπαραστάσεις κειμένου, Transformers, sentence embeddings, FAISS και RAG. Εξηγεί επίσης τις μετρικές ανάκτησης και αυτόματης αξιολόγησης απαντήσεων. Το Κεφάλαιο 3 περιγράφει το dataset, τις κοινές πειραματικές συνθήκες, τα συγκεκριμένα checkpoints και τον τρόπο μέτρησης. Το Κεφάλαιο 4 παρουσιάζει την αρχιτεκτονική και τις αρμοδιότητες των modules, με ένα απλό διάγραμμα της ροής δεδομένων.

Το Κεφάλαιο 5 συγκεντρώνει τα πραγματικά αποτελέσματα σε πίνακες και αναφορές στα υπάρχοντα γραφήματα. Το Κεφάλαιο 6 συνδέει τις παρατηρήσεις με τα ερευνητικά ερωτήματα και διαχωρίζει τις αποδεδειγμένες διαφορές από τις πιθανές ερμηνείες. Το Κεφάλαιο 7 συνοψίζει τα συμπεράσματα, τα όριά τους και πιθανές κατευθύνσεις μελλοντικής εργασίας. Η βιβλιογραφία τεκμηριώνει τις θεωρητικές έννοιες και τις τεχνολογίες, ενώ τα εσωτερικά πειραματικά τεκμήρια επιτρέπουν την επαλήθευση των αριθμητικών αναφορών.

<a id="chapter-2"></a>

## Κεφάλαιο 2 — Θεωρητικό υπόβαθρο

<a id="section-2-1"></a>

### 2.1 Επεξεργασία φυσικής γλώσσας

Η Επεξεργασία Φυσικής Γλώσσας αφορά υπολογιστικές μεθόδους ανάλυσης και παραγωγής ανθρώπινου λόγου. Στην ανάκτηση πληροφοριών η είσοδος είναι συνήθως ένα ερώτημα και μια συλλογή documents. Το ζητούμενο είναι η κατάταξη των documents ως προς τη σχετικότητά τους. Στην παραγωγή απαντήσεων το αποτέλεσμα είναι ένα νέο κείμενο που απαντά στην ερώτηση. Η εργασία συνδέει αυτές τις δύο λειτουργίες, αλλά τις αξιολογεί ξεχωριστά, ώστε να μη συγχέεται η εύρεση πληροφορίας με τη χρήση της.

<a id="section-2-2"></a>

### 2.2 Διανυσματικές αναπαραστάσεις κειμένου

Για να συγκριθούν κείμενα αριθμητικά, χρειάζεται μια συνάρτηση αναπαράστασης. Οι αναπαραστάσεις που βασίζονται στην παρουσία όρων δίνουν έμφαση στο λεξιλόγιο. Οι πυκνές αναπαραστάσεις χρησιμοποιούν έναν σταθερό αριθμό πραγματικών συνιστωσών και επιδιώκουν να κωδικοποιούν χρήσιμες σχέσεις μεταξύ κειμένων. Ένας sentence encoder μπορεί να περιγραφεί ως συνάρτηση \(f(t)\in\mathbb{R}^{d}\), όπου \(t\) είναι το κείμενο και \(d\) η διάσταση του embedding [4].

Οι συνιστώσες δεν είναι προκαθορισμένα πεδία όπως «θέμα» ή «συγγραφέας». Προκύπτουν από την εκπαίδευση του μοντέλου και χρησιμοποιούνται από κοινού για συγκρίσεις. Η διάσταση δεν αποτελεί από μόνη της μέτρο ποιότητας. Ένα μεγαλύτερο διάνυσμα περιέχει περισσότερες αριθμητικές τιμές, αλλά το αν βελτιώνει την ανάκτηση εξαρτάται από το checkpoint και τα δεδομένα της εφαρμογής. Στο project η χρησιμότητα της αναπαράστασης ελέγχεται μέσω των πραγματικών rankings.

<a id="section-2-3"></a>

### 2.3 Word embeddings και sentence embeddings

Τα word embeddings αναπαριστούν λέξεις ή tokens. Οι σύγχρονοι contextual encoders μπορούν να δίνουν διαφορετική αναπαράσταση στο ίδιο token ανάλογα με το περιβάλλον του, όπως συμβαίνει στο BERT [2]. Για την αναζήτηση προτάσεων, όμως, απαιτείται συνήθως ένα ενιαίο διάνυσμα ανά κείμενο. Τα sentence embeddings συγκεντρώνουν την πληροφορία της ακολουθίας σε μια σταθερή έξοδο, με μηχανισμό pooling και κατάλληλη εκπαίδευση για σύγκριση κειμένων [4, 6–8].

Η ορολογία «sentence» δεν περιορίζει την είσοδο σε μία γραμματικά ολοκληρωμένη πρόταση. Τα χρησιμοποιούμενα μοντέλα μπορούν να αναπαραστήσουν και σύντομα paragraphs [6–8]. Αυτό επιτρέπει την εφαρμογή τους στα chunks του project. Ωστόσο, τα chunks ορίζονται με βάση αριθμό λέξεων και μπορεί να τελειώνουν μέσα σε πρόταση. Η δυνατότητα δημιουργίας embedding δεν εγγυάται ότι κάθε τέτοιο απόσπασμα διατηρεί όλο το απαραίτητο νόημα.

<a id="section-2-4"></a>

### 2.4 Transformers και BERT

Η αρχιτεκτονική Transformer χρησιμοποιεί attention για να υπολογίζει σχέσεις μεταξύ θέσεων μιας ακολουθίας. Το self-attention επιτρέπει στις αναπαραστάσεις των tokens να λαμβάνουν υπόψη άλλα tokens του ίδιου κειμένου. Οι πληροφορίες θέσης συμπληρώνουν τον μηχανισμό, ώστε η σειρά των στοιχείων να μην αγνοείται. Διαδοχικά layers συνδυάζουν attention και νευρωνικά υποδίκτυα για την επεξεργασία της ακολουθίας [1].

Το BERT είναι μοντέλο βασισμένο στον Transformer encoder, με προεκπαίδευση που αξιοποιεί συμφραζόμενα και από τις δύο πλευρές ενός token. Η αρχική εργασία δείχνει πώς οι προεκπαιδευμένες αναπαραστάσεις μπορούν να προσαρμοστούν σε διαφορετικές εργασίες NLP [2]. Στην παρούσα πτυχιακή το BERT αποτελεί θεωρητικό υπόβαθρο. Δεν χρησιμοποιείται ένα επιπλέον raw BERT checkpoint ως τέταρτο embedding model. Η αξιολόγηση αφορά μόνο τους τρεις sentence encoders που περιγράφονται στη Μεθοδολογία.

<a id="section-2-5"></a>

### 2.5 Sentence-BERT και Sentence Transformers

Το Sentence-BERT προσαρμόζει BERT-based δίκτυα με siamese και triplet δομές, ώστε να παράγονται sentence embeddings κατάλληλα για συγκρίσεις με Cosine Similarity similarity [4]. Η ανεξάρτητη κωδικοποίηση των κειμένων επιτρέπει την αποθήκευση των document embeddings πριν από την εμφάνιση μιας ερώτησης. Κατά την αναζήτηση χρειάζεται η κωδικοποίηση του query και η σύγκρισή του με τα ήδη διαθέσιμα vectors.

Η βιβλιοθήκη Sentence Transformers παρέχει κοινό interface για διαφορετικά sentence embedding checkpoints και εφαρμογές semantic search [22]. Συνεπώς, το όνομα της βιβλιοθήκης δεν δηλώνει ένα μοναδικό backbone. Στο project MiniLM, MPNet και DistilRoBERTa φορτώνονται όλα μέσω της ίδιας βιβλιοθήκης. Το alias `sbert` ονομάζει μόνο το MiniLM baseline. Η σύγκριση «SBERT έναντι MPNet» δεν πρέπει επομένως να ερμηνεύεται ως σύγκριση αμοιβαία αποκλειόμενων τεχνολογικών κατηγοριών.

<a id="section-2-6"></a>

### 2.6 Τα μοντέλα που χρησιμοποιήθηκαν

Το MiniLM συνδέεται με την απόσταξη γνώσης από μεγαλύτερα Transformer μοντέλα σε μικρότερα δίκτυα [23]. Το συγκεκριμένο `sentence-transformers/all-MiniLM-L6-v2` είναι sentence embedding checkpoint με έξοδο 384 διαστάσεων [6]. Αποτελεί το baseline του project. Η χρήση του μικρότερου διανύσματος είναι πραγματικό χαρακτηριστικό της υλοποίησης, αλλά η επίδρασή του στον χρόνο εξετάζεται από τις μετρήσεις και όχι μόνο από την ονομασία του.

Το MPNet συνδυάζει στοιχεία masked και permuted language modeling κατά την προεκπαίδευση, λαμβάνοντας υπόψη εξαρτήσεις μεταξύ προβλεπόμενων tokens και πληροφορία θέσης [5]. Το `sentence-transformers/all-mpnet-base-v2` είναι η sentence-level προσαρμογή που χρησιμοποιείται εδώ και παράγει 768 διαστάσεις [7]. Δεν αξιολογείται η προεκπαίδευση του MPNet σε γενικά benchmarks ούτε εκπαιδεύεται εκ νέου το μοντέλο.

Το RoBERTa επανεξετάζει επιλογές της προεκπαίδευσης BERT και δείχνει τη σημασία των συνθηκών εκπαίδευσης [3]. Το project χρησιμοποιεί `sentence-transformers/all-distilroberta-v1`, με backbone DistilRoBERTa και έξοδο 768 διαστάσεων [8]. Πρόκειται για sentence encoder και όχι για raw RoBERTa με αυθαίρετη εξαγωγή ενός token. Οι διαφορές από τα άλλα checkpoints περιλαμβάνουν περισσότερους παράγοντες από το όνομα του backbone, επομένως δεν απομονώνεται ένας μοναδικός αρχιτεκτονικός μηχανισμός.

<a id="section-2-7"></a>

### 2.7 Σημασιολογική ομοιότητα και αναζήτηση

Η σημασιολογική ομοιότητα περιγράφει πόσο κοντά είναι δύο κείμενα ως προς το περιεχόμενό τους. Στο vector retrieval εκτιμάται μέσω μιας μετρικής πάνω στα embeddings. Η ανάκτηση επιλέγει τα πρώτα K στοιχεία μιας κατάταξης· το K δηλώνει αριθμό αποτελεσμάτων και όχι κατώφλι βεβαιότητας. Ένα query μπορεί να επιστρέψει K chunks ακόμη και όταν κανένα δεν περιέχει επαρκή τεκμηρίωση.

Στην εργασία τα document-level αποτελέσματα προκύπτουν αφού καταταχθούν όλα τα chunks και κρατηθεί το πρώτο chunk κάθε document. Το Top-3 context του RAG ακολουθεί διαφορετικό κανόνα: κρατά τα πρώτα τρία chunks χωρίς αφαίρεση επαναλαμβανόμενων documents. Η διαφορά αυτή είναι απαραίτητη για τη σωστή ερμηνεία των αποτελεσμάτων.

<a id="section-2-8"></a>

### 2.8 Cosine Similarity similarity

Για δύο μη μηδενικά διανύσματα \(x,y\), η Cosine Similarity similarity ορίζεται ως:

\[
\operatorname{cos}(x,y)=\frac{x\cdot y}{\|x\|_2\|y\|_2}.
\]

Μεγαλύτερη τιμή σημαίνει μικρότερη γωνία μεταξύ των vectors. Όταν έχουν unit-L2 normalization, η μετρική ισούται με το inner product και υποστηρίζεται από `IndexFlatIP` στο FAISS [10]. Δεν είναι πιθανότητα ότι ένα document είναι σωστό. Η απόλυτη τιμή δεν μεταφέρεται ως κοινό confidence score μεταξύ διαφορετικών encoders.

<a id="section-2-9"></a>

### 2.9 Euclidean Distance distance

Η Euclidean Distance distance είναι:

\[
d_2(x,y)=\sqrt{\sum_{i=1}^{d}(x_i-y_i)^2}.
\]

Μικρότερη απόσταση σημαίνει μεγαλύτερη εγγύτητα. Το `IndexFlatL2` επιστρέφει squared L2, και το project εφαρμόζει τετραγωνική ρίζα πριν παρουσιάσει το score [10, 24]. Για unit vectors ισχύει \(d_2(x,y)^2=2-2\operatorname{cos}(x,y)\). Έτσι Cosine Similarity και Euclidean Distance δίνουν μαθηματικά ισοδύναμη κατάταξη, με πιθανές διαφορές μόνο λόγω αριθμητικής ακρίβειας ή ισοπαλιών.

<a id="section-2-10"></a>

### 2.10 Manhattan Distance distance

Η Manhattan Distance distance ορίζεται ως:

\[
d_1(x,y)=\sum_{i=1}^{d}|x_i-y_i|.
\]

Και εδώ οι μικρότερες τιμές κατατάσσονται πρώτες. Στο project υλοποιείται με `METRIC_L1` σε flat FAISS index [10]. Δεν έχει την προηγούμενη ισοδυναμία με Cosine Similarity για unit vectors. Η επίδρασή της αξιολογείται μέσω Accuracy@1, Recall@K και MRR, χωρίς άμεση αντιπαραβολή της αριθμητικής κλίμακάς της με τις άλλες μετρικές.

<a id="section-2-11"></a>

### 2.11 Vector indexing και FAISS

Ένα vector index αποθηκεύει διανύσματα και υποστηρίζει αναζήτηση κοντινών στοιχείων. Το FAISS είναι βιβλιοθήκη similarity search και δεν απαιτεί ανεξάρτητο database server [9, 10]. Η πτυχιακή χρησιμοποιεί flat indexes, τα οποία εξετάζουν όλα τα αποθηκευμένα vectors. Για 24 chunks η εξαντλητική αναζήτηση είναι απλή και αποφεύγει επιπλέον παραμέτρους approximate indexing.

Η επιλογή αυτή διατηρεί το retrieval αποτέλεσμα ανεπηρέαστο από approximate-search σφάλματα. Δεν αποδεικνύει, όμως, ότι ο ίδιος σχεδιασμός είναι αποδοτικός σε εκατομμύρια documents. Η βιβλιογραφική αναφορά του FAISS περιλαμβάνει μεγάλης κλίμακας και GPU αναζήτηση [9], ενώ το συγκεκριμένο πείραμα χρησιμοποιεί αποκλειστικά μικρό CPU index.

<a id="section-2-12"></a>

### 2.12 RAG και ρόλος του context

Η βασική λειτουργία RAG συνδυάζει εξωτερική ανάκτηση και παραγωγή απάντησης [11]. Στην παρούσα υλοποίηση ο retriever επιλέγει chunks, αυτά συνενώνονται σε context και ο generator λαμβάνει context και question μέσα σε ένα σταθερό prompt. Δεν γίνεται fine-tuning ή ενιαία εκπαίδευση των δύο μοντέλων.

Το context παρέχει διαθέσιμη τεκμηρίωση, αλλά η σωστή αξιοποίησή του χρειάζεται έλεγχο. Η παράλειψη ενός σχετικού chunk, η επανάληψη όμοιων αποσπασμάτων και η προσθήκη μη υποστηριζόμενων πληροφοριών στην απάντηση είναι διαφορετικά προβλήματα. Η αξιολόγηση του retriever δεν καλύπτει αυτόματα τη συμπεριφορά του generator. Για αυτό η Μεθοδολογία προβλέπει χωριστές μετρικές και ανθρώπινο έλεγχο groundedness.

<a id="section-2-13"></a>

### 2.13 Retrieval metrics

Η **Accuracy@1**, ισοδύναμη με Hit@1 εδώ, λαμβάνει τιμή 1 όταν το πρώτο document είναι labeled relevant και 0 διαφορετικά. Η **Recall@K** ισούται με το πλήθος relevant documents στα πρώτα K, διαιρεμένο με το συνολικό πλήθος των labeled relevant documents της ερώτησης. Η **Hit@K** ελέγχει μόνο αν υπάρχει έστω ένα relevant document στα πρώτα K. Έτσι Hit@K και Recall@K διαφέρουν όταν υπάρχουν πολλαπλά relevance labels.

Η **reciprocal rank** είναι \(1/r\), όπου \(r\) η θέση του πρώτου relevant document, και 0 όταν δεν ανακτηθεί κανένα. Η **MRR** είναι ο μέσος όρος των reciprocal ranks στις ερωτήσεις. Στο project υπολογίζεται στο πλήρες ranking των 12 documents, όχι μόνο μέχρι K=5 [24]. Οι μετρικές χρησιμοποιούν document labels· δεν υπάρχει ανεξάρτητο gold annotation για κάθε chunk.

<a id="section-2-14"></a>

### 2.14 BLEU, ROUGE και METEOR

Η BLEU προτάθηκε για αυτόματη αξιολόγηση μετάφρασης και εξετάζει αντιστοιχίσεις n-grams με references, μαζί με ποινή για υπερβολικά σύντομη έξοδο [12]. Εδώ εφαρμόζεται sentence BLEU-4 με smoothing, σύμφωνα με την υλοποίηση NLTK [15]. Ο μέσος των sentence scores διαφέρει από έναν corpus BLEU υπολογισμό και δηλώνεται ρητά στα αποτελέσματα.

Η ROUGE αναπτύχθηκε για αξιολόγηση περιλήψεων [13]. Η ROUGE-1 εξετάζει κοινά unigrams και η ROUGE-L τη μεγαλύτερη κοινή υποακολουθία. Το project αναφέρει F1, με stemming από το `rouge-score` [17]. Η METEOR συνδυάζει ευθυγραμμίσεις tokens, stemming, συνώνυμα και επίδραση της διάταξης των αντιστοιχίσεων [14, 16]. Εδώ χρησιμοποιεί WordNet 3.0.

Οι μετρικές αυτές δεν ελέγχουν αν κάθε ισχυρισμός είναι αληθής ή στηρίζεται στο context. Μια σωστή παράφραση μπορεί να έχει χαμηλό overlap, ενώ μια απάντηση με κοινές λέξεις μπορεί να περιέχει λάθη. Στην πτυχιακή αντιμετωπίζονται ως συμπληρωματικές ενδείξεις lexical ποιότητας και όχι ως τελική απόδειξη semantic correctness.

<a id="section-2-15"></a>

### 2.15 Συναφής βιβλιογραφία του θέματος

Η μελέτη ARAG εξετάζει διαφορετικά semantic embeddings για αραβική ανάκτηση και χρησιμοποιεί Recall@K σε συγκεκριμένο dataset [19]. Είναι σχετική με τη λογική σύγκρισης encoders, αλλά τα δικά της αποτελέσματα δεν μεταφέρονται στο αγγλικό corpus της πτυχιακής. Η εργασία των Rau και συνεργατών εξετάζει συμπίεση context για αποδοτικότερη παραγωγή σε RAG [20]. Αναφέρεται για τη σύνδεση context και χρόνου, χωρίς να υλοποιείται η μέθοδός της εδώ.

Το Multilingual Universal Sentence Encoder αποτελεί σχετική προσέγγιση sentence representations και semantic retrieval [21]. Περιλαμβανόταν στην αρχική βιβλιογραφία του θέματος, αλλά δεν χρησιμοποιήθηκε στα τελικά πειράματα. Η βιβλιογραφική αναφορά αφορά την έκδοση ACL 2020, όπως επιβεβαιώνεται από την επίσημη καταχώριση. Δεν αναφέρονται πειραματικά αποτελέσματα USE ή API embeddings ως μέρος της παρούσας σύγκρισης.

<a id="chapter-3"></a>

## Κεφάλαιο 3 — Μεθοδολογία

<a id="section-3-1"></a>

### 3.1 Ερευνητική προσέγγιση

Η εργασία ακολουθεί συγκριτική πειραματική προσέγγιση με σταθερό corpus και evaluation set. Μεταβάλλεται ο sentence encoder και, στο retrieval-only σκέλος, η μετρική σύγκρισης των vectors. Οι υπόλοιπες συνθήκες διατηρούνται κοινές. Στο RAG χρησιμοποιείται μόνο Cosine Similarity, ώστε η κύρια σύγκριση να αλλάζει τον encoder και να κρατά ίδιο το generation model, το prompt και το Top-3 context.

Η πειραματική έκδοση είναι `thesis-final-v1`. Το τελικό run έχει αναγνωριστικό `20261001T110842_249594Z` και εκτελέστηκε την 1 Οκτωβρίου 2026. Η περιγραφή βασίζεται στα configurations, στα manifests, στον source code και στα raw αποτελέσματα αυτού του run [24]. Δεν αναμειγνύονται τα παλαιότερα δοκιμαστικά RAG αποτελέσματα των τριών ερωτήσεων με την τελική αξιολόγηση των 24.

<a id="section-3-2"></a>

### 3.2 Dataset

Το `data/documents.json` περιλαμβάνει 12 σύντομα αγγλικά κείμενα που δημιουργήθηκαν για το project. Κάθε εγγραφή έχει μοναδικό `id`, `title` και `text`. Οι θεματικές καλύπτουν sentence embeddings, RAG, Cosine Similarity similarity, chunking, FAISS, retrieval evaluation, reproducibility, lexical/semantic search, διαχωρισμό δεδομένων, answer metrics, runtime/resource costs και Euclidean Distance/Manhattan Distance distances.

Πρόκειται για μικρό, ελεγχόμενο corpus ανάπτυξης και όχι για συλλογή πραγματικών ερωτημάτων χρηστών ή δημόσιο benchmark. Η επιλογή διευκολύνει τον έλεγχο της ορθότητας της υλοποίησης και την αναγνώριση του document που αναμένεται να ανακτηθεί. Ταυτόχρονα, η στενή θεματολογία και το περιορισμένο μέγεθος μειώνουν την αντιπροσωπευτικότητα. Δεν υποστηρίζονται συμπεράσματα για ελληνικά κείμενα, μεγάλες συλλογές ή άλλα γνωστικά πεδία.

<a id="section-3-3"></a>

### 3.3 Προεπεξεργασία

Η `clean_text` εφαρμόζει Unicode normalization NFKC και αντικαθιστά διαδοχικούς whitespace χαρακτήρες με ένα κενό. Αφαιρεί επίσης τα αρχικά και τελικά κενά. Δεν πραγματοποιεί stopword removal, stemming ή μετατροπή του corpus σε πεζά. Η στίξη και οι λέξεις διατηρούνται. Ο ίδιος καθαρισμός εφαρμόζεται στα queries πριν από την κωδικοποίησή τους.

Η περιορισμένη επεξεργασία επιλέγεται για να διατηρείται το κείμενο αναγνώσιμο και να μη μεταβάλλονται τα συμφραζόμενα που χρησιμοποιούν οι encoders. Το lowercase/tokenization των answer metrics αποτελεί χωριστό στάδιο αξιολόγησης. Δεν πρέπει να περιγράφεται ως preprocessing των documents ή του generation context.

<a id="section-3-4"></a>

### 3.4 Chunking

Τα documents χωρίζονται σε παράθυρα έως 80 λέξεων με overlap 20 λέξεων. Το βήμα μεταξύ διαδοχικών παραθύρων είναι 60 λέξεις. Στο τέλος κάθε document το τελευταίο chunk μπορεί να είναι μικρότερο. Η υλοποίηση σταματά όταν έχει καλυφθεί το τέλος του κειμένου και δεν προσθέτει περιττό τελευταίο παράθυρο.

Προκύπτουν 24 chunks συνολικά. Κάθε chunk διατηρεί `chunk_id`, `document_id`, τίτλο, αρχική και τελική θέση λέξης και κείμενο. Τα ίδια όρια χρησιμοποιούνται για όλους τους encoders. Το chunking είναι word-based και δεν εγγυάται όρια προτάσεων. Πριν από το encoding ελέγχεται το πραγματικό μήκος με τον tokenizer κάθε μοντέλου, ώστε να αποφεύγεται σιωπηλό truncation.

<a id="section-3-5"></a>

### 3.5 Embedding models

Χρησιμοποιούνται μόνο τα τρία λειτουργικά checkpoints του project. Όλα εκτελούνται τοπικά, μέσω Sentence Transformers, χωρίς fine-tuning στο corpus. Οι τιμές διαστάσεων και layers διασταυρώθηκαν με τα αποτελέσματα και τα αποθηκευμένα model configurations. Οι model cards παρέχουν το σχετικό υπόβαθρο [6–8]. Ο Πίνακας 3.1 συνδέει τα σταθερά ονόματα του κειμένου με τα πλήρη επίσημα identifiers.

<a id="table-3-1"></a>

**Πίνακας 3.1 — Embedding models και πραγματικά χαρακτηριστικά.**

| Όνομα στο κείμενο | Επίσημο checkpoint / model identifier | Backbone | Embedding dimension | Local/API | Κύρια χαρακτηριστικά |
| --- | --- | --- | ---: | --- | --- |
| MiniLM (SBERT) | `sentence-transformers/all-MiniLM-L6-v2` | MiniLM, BERT-type encoder, 6 layers | 384 | Local CPU | Baseline, sentence embeddings, input limit 256 tokens |
| MPNet | `sentence-transformers/all-mpnet-base-v2` | MPNet encoder, 12 layers | 768 | Local CPU | Sentence-level checkpoint, input limit 384 tokens |
| DistilRoBERTa | `sentence-transformers/all-distilroberta-v1` | DistilRoBERTa, RoBERTa-type encoder, 6 layers | 768 | Local CPU | Sentence-level checkpoint, input limit 512 tokens |

Οι input limits είναι τα πραγματικά `max_seq_length` των sentence encoders. Δεν παρουσιάζονται ως καθολικά όρια όλων των μοντέλων της αντίστοιχης οικογένειας. Τα aliases `sbert`, `mpnet`, `roberta` χρησιμοποιούνται στα CSV και στην CLI. USE και OpenAI embeddings δεν αξιολογήθηκαν.

<a id="section-3-6"></a>

### 3.6 Vector indexing

Τα embeddings αποθηκεύονται ως contiguous float32 vectors και έχουν unit-L2 normalization. Η ίδια κανονικοποίηση εφαρμόζεται στα query vectors και στις τρεις μετρικές. Για Cosine Similarity χρησιμοποιείται `IndexFlatIP`, για Euclidean Distance `IndexFlatL2` και για Manhattan Distance `IndexFlat` με `METRIC_L1` [10]. Όλα τα indexes είναι εξαντλητικά, χωρίς approximate-search παραμέτρους.

Μεγαλύτερο Cosine Similarity score σημαίνει προηγούμενη θέση στην κατάταξη. Για τις δύο αποστάσεις προηγείται η μικρότερη τιμή. Η squared L2 έξοδος του FAISS μετατρέπεται σε Euclidean Distance distance με τετραγωνική ρίζα. Για normalized vectors Cosine Similarity και Euclidean Distance έχουν ισοδύναμη κατάταξη. Η επιλογή normalization είναι κοινή συνθήκη του πειράματος και πρέπει να συνοδεύει κάθε ερμηνεία της σύγκρισης metrics.

<a id="section-3-7"></a>

### 3.7 Retrieval pipeline

Στο retrieval-only σκέλος τα documents φορτώνονται, καθαρίζονται, χωρίζονται σε chunks και κωδικοποιούνται ανά μοντέλο. Κάθε query κωδικοποιείται μία φορά ανά encoder. Το ίδιο query vector χρησιμοποιείται στις τρεις μετρικές του συγκεκριμένου encoder. Ανακτώνται και κατατάσσονται όλα τα 24 chunks.

Για document-level evaluation κρατείται η πρώτη εμφάνιση κάθε document στο chunk ranking, δηλαδή το καλύτερα καταταγμένο chunk του. Προκύπτει πλήρες ranking 12 διαφορετικών documents. Τα CSV αναφέρουν Top-5 documents, αλλά η MRR υπολογίζεται στο πλήρες ranking. Η διαδικασία εκτελείται για 3 encoders × 3 metrics × 24 queries, δίνοντας 216 per-query γραμμές και 2.592 γραμμές πλήρους document ranking.

<a id="section-3-8"></a>

### 3.8 RAG pipeline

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

<a id="section-3-9"></a>

### 3.9 Evaluation dataset

Το `data/queries.json` περιλαμβάνει 24 εγγραφές με `id`, `query`, `reference_answer` και `relevant_document_ids`. Ελέγχονται μοναδικά IDs, μη κενές ερωτήσεις/references, duplicate question texts και έγκυρα relevance labels. Οι q08 και q17 έχουν δύο relevant documents, ενώ οι υπόλοιπες έχουν ένα. Τα labels είναι document-level και δεν προσδιορίζουν ανεξάρτητα ποιο μεμονωμένο chunk αρκεί για την απάντηση.

Οι ερωτήσεις δημιουργήθηκαν γνωρίζοντας το corpus και αποτελούν development evaluation set. Δεν υπάρχει ξεχωριστό held-out test split. Τα αρχεία επιτρέπουν την τεχνική διασταύρωση των labels, αλλά δεν περιλαμβάνουν καταγεγραμμένο ανεξάρτητο πρωτόκολλο annotation ή inter-annotator agreement.

[TO BE COMPLETED: τεκμηρίωση της προέλευσης/σύνταξης των documents, ερωτήσεων και reference answers, καθώς και του ανθρώπινου ελέγχου των relevance labels, εφόσον έχει πραγματοποιηθεί.]

<a id="section-3-10"></a>

### 3.10 Retrieval evaluation

Υπολογίζονται Accuracy@1, Hit@3, Recall@3, Recall@5 και reciprocal rank ανά query. Η MRR είναι ο μέσος όρος της reciprocal rank των 24 queries. Οι ορισμοί ακολουθούν την ενότητα 2.13 και την `evaluate_ranking` [24]. Κάθε relevant document μετρά μία φορά, ανεξάρτητα από τον αριθμό ανακτημένων chunks του.

Τα συγκεντρωτικά scores είναι arithmetic means ανά encoder και metric. Η τελική παρουσίαση δεν συγκρίνει raw distances μεταξύ διαφορετικών κλιμάκων. Το overall table επιλέγει retrieval metric με υψηλότερη MRR και, σε ισοπαλία, Accuracy@1. Αν παραμένει ισοπαλία, αναφέρει όλες τις metrics. Αυτή η επιλογή αφορά μόνο retrieval· οι RAG scores παραμένουν Cosine Similarity.

<a id="section-3-11"></a>

### 3.11 Answer evaluation και ανθρώπινος έλεγχος

Κάθε generated answer συγκρίνεται με ένα reference answer. Η BLEU είναι sentence BLEU-4 με lowercase Treebank tokenization και smoothing method1. Οι ROUGE-1 και ROUGE-L αναφέρονται ως F1 με Porter stemming. Η METEOR υπολογίζεται με NLTK, stemming και WordNet 3.0 [15–17]. Τα final means υπολογίζονται στις successful απαντήσεις. Στο συγκεκριμένο run δεν υπάρχουν failed rows, επομένως κάθε mean βασίζεται σε 24 απαντήσεις.

Η ανθρώπινη αξιολόγηση έχει προετοιμαστεί για τις q02, q03, q06, q08, q09, q10, q11 και q17 σε όλα τα models, δηλαδή 24 εγγραφές. Περιλαμβάνει question, reference, context, generated answer και κενά correctness, relevance, groundedness, notes. Η κλίμακα είναι 1 πολύ κακό, 2 κακό, 3 μέτριο, 4 καλό, 5 πολύ καλό. Δεν έχουν συμπληρωθεί βαθμολογίες και δεν εξάγεται ανθρώπινο score.

<a id="section-3-12"></a>

### 3.12 Experimental setup και χρονόμετρα

Ο Πίνακας 3.2 συνοψίζει τις κοινές πειραματικές παραμέτρους και ο Πίνακας 3.3 τα ακριβή revisions.

<a id="table-3-2"></a>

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

<a id="table-3-3"></a>

**Πίνακας 3.3 — Pinned revisions.**

| Checkpoint | Revision |
| --- | --- |
| sentence-transformers/all-MiniLM-L6-v2 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| sentence-transformers/all-mpnet-base-v2 | `e8c3b32edf5434bc2275fc9bab85f82640a19130` |
| sentence-transformers/all-distilroberta-v1 | `842eaed40bee4d61673a81c92d5689a8fed7a09f` |
| Qwen/Qwen2.5-0.5B-Instruct | `7ae557604adf67be50417f59c2c2f167def9a775` |

Το retrieval-only πείραμα χρησιμοποιεί ξεχωριστό process ανά encoder, ένα encoder warmup και ένα search warmup ανά metric. Ακολουθεί μία πλήρης διέλευση των queries. Δεν υπάρχουν repeated timing trials ή confidence intervals. Το RAG δεν έχει καταγεγραμμένο χωριστό generation warmup· οι μέσοι χρόνοι του αφορούν τις πραγματικές 24 ερωτήσεις ανά encoder.

Ο standalone retrieval χρόνος περιλαμβάνει FAISS search, μετατροπή αποτελεσμάτων και document deduplication, χωρίς query encoding. Ο RAG retrieval-stage χρόνος περιλαμβάνει query encoding, search, δημιουργία και καταγραφή context και document-level retrieval evaluation. Ο generation χρόνος καλύπτει την παραγωγή tokens και την αποκωδικοποίηση, αλλά εξαιρεί την προετοιμασία και το tokenization του prompt. Ο συνολικός RAG χρόνος περιλαμβάνει και αυτή την προετοιμασία, εξαιρώντας loading και answer scoring. Η φόρτωση encoders περιλαμβάνει runtime imports, ενώ ο καταγεγραμμένος LLM load timer ξεκινά μετά τα imports. Οι χρόνοι αυτοί έχουν διαφορετικά scopes και δεν συγκρίνονται ως ταυτόσημες λειτουργίες.

<a id="section-3-13"></a>

### 3.13 Hardware και software

Το καταγεγραμμένο περιβάλλον εκτέλεσης παρουσιάζεται στον Πίνακα 3.4.

<a id="table-3-4"></a>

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

<a id="chapter-4"></a>

## Κεφάλαιο 4 — Υλοποίηση

<a id="section-4-1"></a>

### 4.1 Αρχιτεκτονική συστήματος

Η υλοποίηση οργανώνεται σε μικρά Python modules, με scripts γραμμής εντολών για retrieval, RAG και πειράματα. Δεν υπάρχει web interface, database server ή cloud υποδομή. Τα δεδομένα είναι JSON αρχεία, το FAISS index αποθηκεύεται τοπικά και τα αποτελέσματα παράγονται ως CSV, JSON, Markdown και υπάρχοντα plots. Η δομή διαχωρίζει την προετοιμασία της συλλογής από την επεξεργασία της ερώτησης [24].

Η πρώτη διαδρομή φορτώνει και κωδικοποιεί τα documents πριν από την αναζήτηση. Η δεύτερη κωδικοποιεί το query με τον ίδιο encoder και χρησιμοποιεί το index για retrieval. Στο RAG προστίθενται η δημιουργία context και η παραγωγή απάντησης. Τα reference answers συνδέονται μόνο με την αξιολόγηση, ώστε να μην αποτελούν πληροφορία εισόδου του generator.

<a id="figure-4-1"></a>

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

<a id="section-4-2"></a>

### 4.2 Δομή project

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

<a id="table-4-1"></a>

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

<a id="section-4-3"></a>

### 4.3 Data loading, preprocessing και chunking

Η φόρτωση απορρίπτει documents χωρίς έγκυρο ID ή μη κενό κείμενο. Τα query labels ελέγχονται έναντι των διαθέσιμων document IDs. Τα configurations ελέγχονται για θετικές τιμές batch size, Top-K και threads, καθώς και για overlap μικρότερο από το chunk size. Έτσι βασικά προβλήματα εισόδου εμφανίζονται πριν από το model inference.

Το chunking λειτουργεί πάνω στο καθαρισμένο κείμενο και διατηρεί offsets λέξεων. Τα σταθερά IDs επιτρέπουν τη σύνδεση των FAISS αποτελεσμάτων με το document προέλευσης και την αποθήκευση πλήρους retrieved context. Η πληροφορία αυτή είναι χρήσιμη για τον έλεγχο των generated answers, επειδή δείχνει ακριβώς ποια αποσπάσματα είχε διαθέσιμα το LLM.

<a id="section-4-4"></a>

### 4.4 Κοινό embedding interface

Η factory `create_embedder` δέχεται το configuration και ένα από τα τρία aliases. Το `SentenceEmbedder` παρέχει `encode(texts)` και `dimension`. Ο caller δεν χρειάζεται διαφορετική ροή για κάθε backbone. Τα pinned revisions δηλώνονται στο config του baseline και στον μικρό κατάλογο των δύο άλλων encoders.

Πριν από το encoding ελέγχονται μη κενές είσοδοι και tokenizer lengths. Τα embeddings επιστρέφονται ως NumPy float32 array με normalization. Ο encoder τίθεται σε evaluation mode, χρησιμοποιεί CPU και κοινά seeds. Το ίδιο instance κωδικοποιεί documents και queries του αντίστοιχου πειράματος. Δεν εφαρμόζεται ειδικό preprocessing ή διαφορετικό chunking ανά μοντέλο.

<a id="section-4-5"></a>

### 4.5 FAISS indexing και αποθήκευση

Το `VectorStore` ελέγχει dimensions, finite τιμές και μη μηδενικά norms πριν δημιουργήσει index. Η επιλογή Cosine Similarity/Euclidean Distance/Manhattan Distance αλλάζει τον τύπο αναζήτησης, διατηρώντας κοινά vectors. Η αποθήκευση περιλαμβάνει serialized FAISS bytes και JSON metadata με chunks, dimension, metric, signature και checksum.

Η byte serialization υποστηρίζει τοπικά Windows paths που περιέχουν ελληνικούς χαρακτήρες. Κατά το cache loading ελέγχονται dataset hash, revisions, chunk settings, normalization και index checksum. Αν η cache δεν ταιριάζει, η επαναχρησιμοποίηση απορρίπτεται. Στο τελικό RAG run τα manifests αναφέρουν επαναχρησιμοποίηση των έγκυρων Cosine Similarity indexes της προηγούμενης retrieval φάσης. Τα checks επιβεβαίωσαν συμφωνία με το νέο τελικό document ranking [24].

<a id="section-4-6"></a>

### 4.6 Semantic retrieval

Η `retrieve` καθαρίζει την ερώτηση, δημιουργεί query embedding και καλεί το FAISS search. Οι χρόνοι query encoding και search καταγράφονται χωριστά. Κάθε αποτέλεσμα συνοδεύεται από rank, metric, score και chunk metadata. Το score ερμηνεύεται ανά metric, ενώ η Euclidean Distance έξοδος εμφανίζεται μετά τη μετατροπή από squared L2.

Το retrieval experiment προσθέτει document deduplication και relevance scoring. Αυτή η λογική δεν αφαιρεί chunks από το context του RAG. Η ανεξάρτητη διαχείριση των δύο χρήσεων αποτρέπει τη σύγχυση document-level Recall@3 με την κάλυψη των τριών πραγματικών context chunks.

<a id="section-4-7"></a>

### 4.7 Context και RAG generation

Η `build_context` συνενώνει μόνο τα επιλεγμένα αποσπάσματα, με μορφή `[chunk_id] text`. Το `LocalGenerator` εφαρμόζει το κοινό prompt και το tokenizer chat template και ελέγχει το input budget πριν από την παραγωγή. Το output αποκωδικοποιείται χωρίς ειδικά tokens. Καταγράφονται απάντηση, prompt/output token counts, generation time και flag όταν το output φτάσει το token cap.

Η `run_rag_question` συνδέει retrieval, context και generation και, όταν υπάρχει evaluation item, προσθέτει metrics. Αν αποτύχει η παραγωγή ή το answer scoring, κρατά το ήδη διαθέσιμο partial result και σαφές error. Τα flags ορίου μήκους δεν αντιμετωπίζονται ως αυτόματη απόδειξη λανθασμένης απάντησης, αλλά παραμένουν ορατά για έλεγχο.

<a id="section-4-8"></a>

### 4.8 Evaluation scripts και results generation

Το `run_experiments.py` εκτελεί τους encoders διαδοχικά σε ξεχωριστά processes και παράγει retrieval summary, per-query rows και πλήρη rankings. Το `run_rag_experiments.py` φορτώνει έναν κοινό generator, επεξεργάζεται τις ίδιες ερωτήσεις για κάθε encoder και γράφει προοδευτικά τα per-question CSV. Τα CSV περιλαμβάνουν τα πραγματικά generated answers· δεν αντικαθίστανται από κείμενα που γράφονται για την παρουσίαση της πτυχιακής.

Το `run_final_experiments.py` καλεί τα δύο υπάρχοντα scripts με το frozen setup. Δημιουργεί νέο raw φάκελο, input/code snapshots και logs. Το reporting υπολογίζει και ελέγχει means, παράγει τους τρεις τελικούς CSV πίνακες, πέντε Markdown tables, επτά plots σε PNG/PDF και το `experiment_report.md`. Τα παλαιότερα raw runs διατηρούνται. Οι final summaries δείχνουν την τελευταία ολοκληρωμένη εκτέλεση.

<a id="section-4-9"></a>

### 4.9 Reproducibility και έλεγχοι

Η ενιαία εντολή τεχνικής αναπαραγωγής, από το project directory και με ενεργό virtual environment, είναι:

```powershell
python run_final_experiments.py
```

Η συγγραφική φάση δεν εκτέλεσε αυτή την εντολή. Χρησιμοποίησε τα ήδη αποθηκευμένα αποτελέσματα και read-only validation. Το σύστημα ελέγχει frozen input hashes, κοινά question sets, reference αντιστοίχιση, row counts, rankings, score directions και συμφωνία plot data με τις summaries. Κατά τον τελικό έλεγχο πέρασαν τα 36 υπάρχοντα unit tests. Χρησιμοποιούν μικρά τεχνητά vectors και προσομοιωμένους encoders/generators όπου χρειάζεται, χωρίς νέα inference πειράματα.

Στην τελική εκτέλεση υπήρχαν 216 retrieval rows και 72 successful RAG rows, χωρίς failures. Το manual CSV προστατεύει συμπληρωμένες βαθμολογίες από overwrite. Η αναπαραγωγιμότητα αφορά τόσο τη δυνατότητα επανάληψης της διαδικασίας όσο και την επαλήθευση κάθε πίνακα από τα raw αρχεία. Δεν μετατρέπει τις διαφορές χρόνου ενός run σε στατιστικά τεκμηριωμένο benchmark.

<a id="chapter-5"></a>

## Κεφάλαιο 5 — Πειραματικά αποτελέσματα

<a id="section-5-1"></a>

### 5.1 Πειραματικές συνθήκες

Παρουσιάζονται μόνο τα αποτελέσματα του τελικού run `20261001T110842_249594Z` [24]. Χρησιμοποιήθηκαν 12 documents, 24 chunks και οι ίδιες 24 ερωτήσεις. Το retrieval σκέλος περιλαμβάνει εννέα συνδυασμούς encoder και metric. Το RAG περιλαμβάνει τρεις encoders με σταθερό Cosine Similarity, Top-3 chunks και κοινό `Qwen/Qwen2.5-0.5B-Instruct`.

Οι 216 retrieval γραμμές, οι 2.592 document-rank γραμμές και οι 72 RAG γραμμές πέρασαν τους ελέγχους ακεραιότητας. Δεν υπάρχουν αποτυχημένες περιπτώσεις ή κενά quality scores. Οι final CSV πίνακες συμφωνούν με τα αρχειοθετημένα artifacts του raw run. Οι τιμές των πινάκων στρογγυλοποιούνται σε τέσσερα δεκαδικά, ενώ οι ετικέτες των γραφημάτων σε τρία· τα CSV διατηρούν την πλήρη ακρίβεια. Οι χρονικές μονάδες δηλώνονται χωριστά.

<a id="section-5-2"></a>

### 5.2 Retrieval results

<a id="table-5-1"></a>

**Πίνακας 5.1 — Document-level retrieval performance σε όλους τους συνδυασμούς.**

| Model | Metric | Accuracy@1 | Recall@3 | Recall@5 | MRR |
| --- | --- | --- | --- | --- | --- |
| MiniLM (SBERT) | Cosine Similarity | 0.8750 | 0.9792 | 0.9792 | 0.9306 |
| MiniLM (SBERT) | Euclidean Distance | 0.8750 | 0.9792 | 0.9792 | 0.9306 |
| MiniLM (SBERT) | Manhattan Distance | 0.8750 | 0.9792 | 0.9792 | 0.9375 |
| MPNet | Cosine Similarity | 0.8333 | 0.9792 | 1.0000 | 0.9097 |
| MPNet | Euclidean Distance | 0.8333 | 0.9792 | 1.0000 | 0.9097 |
| MPNet | Manhattan Distance | 0.8750 | 0.9792 | 1.0000 | 0.9375 |
| DistilRoBERTa | Cosine Similarity | 0.9167 | 0.9792 | 1.0000 | 0.9583 |
| DistilRoBERTa | Euclidean Distance | 0.9167 | 0.9792 | 1.0000 | 0.9583 |
| DistilRoBERTa | Manhattan Distance | 0.8750 | 0.9792 | 1.0000 | 0.9375 |

Πηγή: [retrieval_summary.csv](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/retrieval_summary.csv).

Στον Πίνακα 5.1, το DistilRoBERTa με Cosine Similarity ή Euclidean Distance εμφανίζει Accuracy@1 0.9167 και MRR 0.9583. Το MiniLM με Cosine Similarity έχει Accuracy@1 0.8750 και MRR 0.9306, ενώ το MPNet έχει 0.8333 και 0.9097 αντίστοιχα. Σε 24 ερωτήσεις οι τιμές Accuracy@1 αντιστοιχούν σε 22, 21 και 20 επιτυχίες πρώτης θέσης.

Το Recall@3 είναι 0.9792 σε όλους τους συνδυασμούς. Το Recall@5 φτάνει 1.0000 για MPNet και DistilRoBERTa, ενώ παραμένει 0.9792 για MiniLM. Το συμπληρωματικό Hit@3 είναι 1.0000 σε όλες τις γραμμές των CSV. Η διαφορά Hit@3 και Recall@3 είναι συμβατή με την ύπαρξη ερωτήσεων με δύο relevant documents: η ανάκτηση ενός σχετικού document δεν συνεπάγεται πλήρη ανάκτηση όλων των labels.

<a id="section-5-3"></a>

### 5.3 Σύγκριση embedding models με Cosine Similarity

Για ευθεία σύγκριση με το RAG παρουσιάζονται και δύο model plots με σταθερό Cosine Similarity.

<a id="figure-5-1"></a>

**Σχήμα 5.1 — Accuracy@1 ανά embedding model, με Cosine Similarity.**

![final_accuracy_at_1.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_accuracy_at_1.png)

Στο Σχήμα 5.1, οι στήλες αντιστοιχούν σε 0.8750, 0.8333 και 0.9167 για MiniLM, MPNet και DistilRoBERTa. Η απόσταση μεταξύ των τιμών αποτυπώνει διαφορετικό πλήθος επιτυχιών πρώτης θέσης, χωρίς να δηλώνει στατιστική σημαντικότητα.

<a id="figure-5-2"></a>

**Σχήμα 5.2 — MRR ανά embedding model, με Cosine Similarity.**

![final_mrr.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_mrr.png)

Στο Σχήμα 5.2, η MRR ακολουθεί την ίδια σειρά encoders ως προς το ύψος των scores: DistilRoBERTa 0.9583, MiniLM 0.9306 και MPNet 0.9097. Επειδή υπολογίζεται στο πλήρες document ranking, λαμβάνει υπόψη και τη θέση του πρώτου relevant document όταν αυτό δεν είναι πρώτο.

<a id="section-5-4"></a>

### 5.4 Σύγκριση distance metrics

Cosine Similarity και Euclidean Distance εμφανίζουν ίδιες retrieval metrics για κάθε encoder. Η συμφωνία αναμένεται λόγω της κοινής unit-L2 normalization και δεν αποτελεί δεύτερο ανεξάρτητο πείραμα με διαφορετική γεωμετρική κατάταξη. Δεν συγκρίνονται οι raw αριθμοί των scores των δύο metrics.

Η Manhattan Distance δίνει Accuracy@1 0.8750 και MRR 0.9375 και στους τρεις encoders. Για MiniLM η MRR αυξάνεται από 0.9306 σε 0.9375, χωρίς αλλαγή της Accuracy@1. Για MPNet αυξάνονται Accuracy@1 και MRR σε σχέση με Cosine Similarity. Για DistilRoBERTa μειώνονται από 0.9167/0.9583 σε 0.8750/0.9375. Το εύρημα περιορίζεται στη συγκεκριμένη κανονικοποίηση και στα υπάρχοντα queries.

<a id="figure-5-3"></a>

**Σχήμα 5.3 — MRR ανά encoder και distance/similarity metric.**

![final_retrieval_by_metric.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_retrieval_by_metric.png)

Το Σχήμα 5.3 απεικονίζει τις εννέα τιμές MRR του Πίνακα 5.1. Οι Manhattan Distance στήλες είναι 0.9375, ενώ οι Cosine Similarity/Euclidean Distance στήλες είναι 0.9306 για MiniLM, 0.9097 για MPNet και 0.9583 για DistilRoBERTa. Δεν απεικονίζει raw distances.

<a id="section-5-5"></a>

### 5.5 RAG answer evaluation

<a id="table-5-2"></a>

**Πίνακας 5.2 — Μέσοι answer scores, με ίδιο LLM, Cosine Similarity και Top-3 chunks.**

| Model | Successful / total | BLEU | ROUGE-1 F1 | ROUGE-L F1 | METEOR | Token-cap flags |
| --- | --- | --- | --- | --- | --- | --- |
| MiniLM (SBERT) | 24 / 24 | 0.0477 | 0.2851 | 0.2206 | 0.3142 | 2 |
| MPNet | 24 / 24 | 0.0547 | 0.2944 | 0.2369 | 0.3223 | 1 |
| DistilRoBERTa | 24 / 24 | 0.0393 | 0.2925 | 0.2208 | 0.3295 | 1 |

Πηγή: [rag_summary.csv](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/rag_summary.csv).

Στον Πίνακα 5.2, το MPNet έχει τον υψηλότερο μέσο BLEU, 0.0547, ROUGE-1 F1, 0.2944, και ROUGE-L F1, 0.2369. Το DistilRoBERTa έχει την υψηλότερη METEOR, 0.3295. Επομένως, οι answer metrics δεν κατατάσσουν ομοιόμορφα τους encoders. Το DistilRoBERTa έχει υψηλότερη retrieval MRR, αλλά χαμηλότερο ROUGE-L από το MPNet.

Το μέσο context document recall, υπολογισμένο μόνο από τα τρία πραγματικά context chunks, είναι 0.9375 για MiniLM και MPNet και 0.9792 για DistilRoBERTa. Αυτή η ποσότητα διαφέρει από το document-level Recall@3 του Πίνακα 5.1, επειδή το context μπορεί να περιέχει δύο chunks του ίδιου document.

<a id="figure-5-4"></a>

**Σχήμα 5.4 — Μέσο ROUGE-L F1 των RAG απαντήσεων.**

![final_rouge_l.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_rouge_l.png)

Το Σχήμα 5.4 δείχνει MiniLM 0.2206, MPNet 0.2369 και DistilRoBERTa 0.2208. Οι τιμές αφορούν lexical overlap με ένα reference ανά ερώτηση και δεν αποτελούν ποσοστό ορθών απαντήσεων.

<a id="figure-5-5"></a>

**Σχήμα 5.5 — Μέσο METEOR των RAG απαντήσεων.**

![final_meteor.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_meteor.png)

Στο Σχήμα 5.5, οι τιμές είναι 0.3142, 0.3223 και 0.3295 αντίστοιχα. Η υψηλότερη τιμή του DistilRoBERTa αφορά αυτή τη συγκεκριμένη metric. Δεν υποκαθιστά έλεγχο correctness ή groundedness.

<a id="section-5-6"></a>

### 5.6 Performance και execution time

<a id="table-5-3"></a>

**Πίνακας 5.3 — Χρόνοι εκτέλεσης και καταγεγραμμένο RSS.**

| Model | Load (s) | 24 chunks (s) | Query embed (ms) | Cosine Similarity retrieval (ms) | RAG retrieve (s) | Generation (s) | RAG total (s) | RSS after encoding (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM (SBERT) | 3.4996 | 0.2486 | 7.4346 | 0.0390 | 0.0084 | 4.4638 | 4.4735 | 474.5703 |
| MPNet | 3.5226 | 1.5752 | 36.5462 | 0.0333 | 0.0417 | 4.3333 | 4.3759 | 820.1719 |
| DistilRoBERTa | 3.5730 | 0.7614 | 18.6328 | 0.0376 | 0.0216 | 4.6017 | 4.6243 | 648.1484 |

Πηγές: οι δύο final summaries [24]. Οι query/retrieval/generation χρόνοι είναι means 24 ερωτήσεων. Ο χρόνος «24 chunks» είναι μία μέτρηση δημιουργίας όλων των chunk embeddings ανά encoder. Τα load timings περιλαμβάνουν imports και δεν αποτελούν αποκλειστικά χρόνο ανάγνωσης weights.

Στον Πίνακα 5.3, το MiniLM δημιούργησε τα document embeddings σε 0.2486 s, το DistilRoBERTa σε 0.7614 s και το MPNet σε 1.5752 s. Ο μέσος query embedding χρόνος ακολουθεί επίσης τη σειρά MiniLM, DistilRoBERTa, MPNet. Ο κοινός generator φορτώθηκε μία φορά, με καταγεγραμμένο model load timer 0.8014 s, ο οποίος έχει διαφορετικό scope από τους encoder load timers.

Ο συνολικός RAG χρόνος είναι περίπου 4.4–4.6 s ανά ερώτηση στην παρούσα εκτέλεση. Το MPNet έχει μέσο 4.3759 s, το MiniLM 4.4735 s και το DistilRoBERTa 4.6243 s. Η σειρά αυτή διαφέρει από τη σειρά κόστους query encoding. Η παραγωγή κειμένου καταλαμβάνει το μεγαλύτερο μέρος του online χρόνου. Δεν πραγματοποιήθηκαν επαναλαμβανόμενα trials για στατιστική σύγκριση timings.

Τα RSS μετά το document encoding είναι 474.5703 MiB, 820.1719 MiB και 648.1484 MiB αντίστοιχα. Πρόκειται για snapshots ολόκληρου process και όχι για peak RAM ή αποκλειστική μνήμη του encoder. Δεν περιγράφουν το συνολικό μέγιστο αποτύπωμα του RAG με φορτωμένο LLM.

<a id="figure-5-6"></a>

**Σχήμα 5.6 — Χρόνος δημιουργίας embeddings για τα 24 chunks.**

![final_embedding_time.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_embedding_time.png)

Το Σχήμα 5.6 παρουσιάζει τις 0.2486, 1.5752 και 0.7614 s του αντίστοιχου πεδίου του retrieval summary. Δεν περιλαμβάνει model loading ή query processing.

<a id="figure-5-7"></a>

**Σχήμα 5.7 — Μέσος συνολικός χρόνος RAG ανά ερώτηση.**

![final_rag_time.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_rag_time.png)

Το Σχήμα 5.7 παρουσιάζει τις 4.4735, 4.3759 και 4.6243 s του RAG summary. Εξαιρεί loading και answer scoring. Το μήκος prompt και generated answer επηρεάζει τον χρόνο generation, επομένως το γράφημα δεν μετρά απομονωμένα την ταχύτητα των embeddings.

<a id="section-5-7"></a>

### 5.7 Κόστος και συνδυαστική παρουσίαση

<a id="table-5-4"></a>

**Πίνακας 5.4 — Διαθέσιμα στοιχεία κόστους.**

| Model | Embedding API cost | Generation API cost | Hardware / electricity |
| --- | --- | --- | --- |
| MiniLM (SBERT) | 0 (local) | 0 (local) | Local CPU/RAM required; electricity and hardware cost not measured |
| MPNet | 0 (local) | 0 (local) | Local CPU/RAM required; electricity and hardware cost not measured |
| DistilRoBERTa | 0 (local) | 0 (local) | Local CPU/RAM required; electricity and hardware cost not measured |

Πηγή: configurations και final cost table [24]. Όλα τα inference μοντέλα είναι τοπικά και έγιναν μηδενικές κλήσεις embedding/generation API. Το μηδενικό API cost δεν ισοδυναμεί με μηδενικό συνολικό λειτουργικό κόστος. Κατανάλωση ηλεκτρικής ενέργειας και κόστος hardware δεν μετρήθηκαν.

<a id="table-5-5"></a>

**Πίνακας 5.5 — Overall comparison χωρίς ενιαίο συνολικό score.**

| Model | Selected retrieval metric | Selected Accuracy@1 | Selected MRR | RAG metric | ROUGE-L | METEOR | Embeddings (s) | RAG (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM (SBERT) | Manhattan Distance | 0.8750 | 0.9375 | Cosine Similarity | 0.2206 | 0.3142 | 0.2486 | 4.4735 |
| MPNet | Manhattan Distance | 0.8750 | 0.9375 | Cosine Similarity | 0.2369 | 0.3223 | 1.5752 | 4.3759 |
| DistilRoBERTa | Cosine Similarity / Euclidean Distance | 0.9167 | 0.9583 | Cosine Similarity | 0.2208 | 0.3295 | 0.7614 | 4.6243 |

Πηγή: [overall_comparison.csv](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/overall_comparison.csv). Τα API costs όλων των γραμμών είναι 0, όπως στον Πίνακα 5.4.

Στον Πίνακα 5.5, η επιλεγμένη retrieval metric προκύπτει από MRR και κατόπιν Accuracy@1. Για MiniLM και MPNet είναι Manhattan Distance, ενώ για DistilRoBERTa υπάρχει ισοπαλία Cosine Similarity/Euclidean Distance. Οι answer scores του ίδιου πίνακα προέρχονται πάντοτε από Cosine Similarity RAG. Δεν αποτελούν αποτελέσματα RAG με Manhattan Distance. Ο πίνακας παρουσιάζει χωριστές επιδόσεις και δεν αθροίζει ετερογενείς μετρικές.

<a id="section-5-8"></a>

### 5.8 Ανθρώπινη αξιολόγηση και περιπτώσεις ορίου

Το final manual template περιλαμβάνει 24 εγγραφές, αλλά οι correctness, relevance και groundedness βαθμολογίες παραμένουν κενές. Δεν υπάρχει διαθέσιμη ανθρώπινη αξιολόγηση για παρουσίαση. Οι τέσσερις token-cap περιπτώσεις είναι MiniLM/q07, MiniLM/q11, MPNet/q11 και DistilRoBERTa/q11. Διατηρούνται στα raw δεδομένα και περιλαμβάνονται στα automatic means. Το flag σημαίνει ότι έφτασαν τα 96 output tokens, όχι ότι έχει αποδειχθεί αποκοπή ή αποτυχία.

[TO BE COMPLETED: συμπλήρωση και τεκμηρίωση της ανθρώπινης αξιολόγησης του manual_evaluation.csv, με στοιχεία αξιολογητή και κριτήρια· έλεγχος των τεσσάρων token-cap περιπτώσεων, με την q07 από το raw αρχείο επειδή δεν ανήκει στο manual subset.]

<a id="chapter-6"></a>

## Κεφάλαιο 6 — Συζήτηση

<a id="section-6-1"></a>

### 6.1 Σύνδεση με τα ερευνητικά ερωτήματα

Τα πειράματα δείχνουν διαφορετικές επιδόσεις των τριών sentence encoders, αλλά η σειρά τους εξαρτάται από το κριτήριο που εξετάζεται. Με Cosine Similarity, το DistilRoBERTa έχει υψηλότερα Accuracy@1 και MRR. Το MPNet έχει υψηλότερα BLEU και ROUGE scores στις RAG απαντήσεις, ενώ το DistilRoBERTa προηγείται στη METEOR. Το MiniLM έχει μικρότερους παρατηρούμενους χρόνους δημιουργίας document και query embeddings [24].

Τα ευρήματα αυτά επιτρέπουν περιγραφική απάντηση στα RQ1–RQ4. Δεν επιτρέπουν να αποδοθεί ένα συνολικό πλεονέκτημα σε ένα μοντέλο για όλες τις εφαρμογές. Η παρούσα συζήτηση βασίζεται στο συγκεκριμένο corpus και διατηρεί χωριστά την ανάκτηση, την ποιότητα απάντησης και τις απαιτήσεις εκτέλεσης. Όπου προτείνεται πιθανή εξήγηση, δεν παρουσιάζεται ως αποδεδειγμένος μηχανισμός.

<a id="section-6-2"></a>

### 6.2 Retrieval performance και διαφορές encoders — RQ1

Το DistilRoBERTa με Cosine Similarity ανακτά relevant document στην πρώτη θέση σε 22 από τις 24 ερωτήσεις, έναντι 21 για MiniLM και 20 για MPNet. Η αντίστοιχη MRR είναι 0.9583, 0.9306 και 0.9097. Το RQ1 επομένως απαντάται θετικά ως προς την ύπαρξη παρατηρούμενων διαφορών. Ωστόσο, η διαφορά μίας ερώτησης αλλάζει την Accuracy@1 κατά περίπου 4.17 ποσοστιαίες μονάδες. Το μικρό πλήθος κάνει την κατάταξη ευαίσθητη σε μεμονωμένες περιπτώσεις.

Η μεγαλύτερη διάσταση δεν συνοδεύεται υποχρεωτικά από υψηλότερο retrieval score. Το MPNet έχει 768 διαστάσεις, αλλά χαμηλότερη Cosine Similarity MRR από το MiniLM των 384. Το DistilRoBERTa επίσης έχει 768 διαστάσεις και υψηλότερη MRR. Τα δεδομένα επομένως δεν υποστηρίζουν μια απλή σχέση «περισσότερες διαστάσεις, καλύτερη ανάκτηση».

Πιθανή ερμηνεία είναι ότι τα checkpoints αναπαριστούν διαφορετικά τις συγκεκριμένες διατυπώσεις, λόγω αρχιτεκτονικής, προεκπαίδευσης και sentence-level προσαρμογής [5–8]. Το πείραμα δεν απομονώνει αυτούς τους παράγοντες. Δεν πραγματοποιήθηκαν ablations με ίδιο training corpus, ίδια dimension ή κοινή εκπαίδευση. Συνεπώς, δεν αποδεικνύεται ότι το RoBERTa backbone γενικά υπερέχει του MPNet ή ότι κάποια συγκεκριμένη διαδικασία εκπαίδευσης προκάλεσε τις διαφορές.

Το κοινό Recall@3 0.9792 και Hit@3 1.0000 δείχνουν ότι οι διαφορές είναι εντονότερες στην πρώτη θέση και στη σειρά των σχετικών documents από ό,τι στην εύρεση έστω ενός relevant document μέσα στις πρώτες τρεις θέσεις. Η παρατήρηση αφορά το μικρό πλήρες ranking των 12 documents. Δεν αποτελεί ένδειξη συμπεριφοράς σε πολύ μεγαλύτερα indexes με περισσότερους δυσδιάκριτους distractors.

<a id="section-6-3"></a>

### 6.3 Επίδραση similarity/distance metric — RQ2

Η πλήρης συμφωνία των Cosine Similarity και Euclidean Distance metrics εξηγείται από τη unit-L2 normalization. Η σχέση \(d_2^2=2-2\operatorname{cos}\) συνδέει τις δύο μετρικές με μονότονη μετατροπή [10]. Το αποτέλεσμα επιβεβαιώνει τη συνεπή εφαρμογή των score directions και της κανονικοποίησης. Δεν τεκμηριώνει δύο ανεξάρτητες επιτυχείς μεθόδους ανάκτησης υπό διαφορετικές συνθήκες.

Η Manhattan Distance αλλάζει τις μετρικές κατάταξης με διαφορετικό τρόπο ανά encoder. Αυξάνει τη MRR του MiniLM και του MPNet, αλλά μειώνει τη MRR του DistilRoBERTa. Επομένως, στο RQ2 δεν προκύπτει μια metric που βελτιώνει όλους τους encoders. Το αποτέλεσμα σχετίζεται με τη γεωμετρία των συγκεκριμένων normalized vectors και δεν μεταφέρεται αυτομάτως σε unnormalized embeddings.

Η ίδια συγκεντρωτική Manhattan Distance MRR 0.9375 για τα τρία μοντέλα δεν συνεπάγεται από μόνη της ίδια επιμέρους rankings. Μια mean metric μπορεί να προκύπτει από διαφορετικές θέσεις επιτυχίας ανά query. Το project διατηρεί τα per-query αποτελέσματα για τέτοιους ελέγχους. Η πτυχιακή δεν συμπεραίνει ισοδυναμία embeddings μόνο από ισότητα ενός συγκεντρωτικού αριθμού.

<a id="section-6-4"></a>

### 6.4 Retrieval και ποιότητα RAG απάντησης — RQ3

Με σταθερό Cosine Similarity, το DistilRoBERTa έχει υψηλότερη retrieval MRR και context document recall από το MPNet. Ωστόσο, το MPNet έχει υψηλότερο ROUGE-L, 0.2369 έναντι 0.2208. Αντίθετα, η METEOR του DistilRoBERTa είναι υψηλότερη, 0.3295 έναντι 0.3223. Η παρατηρούμενη σειρά retrieval δεν μεταφέρεται ομοιόμορφα σε όλες τις answer metrics.

Το RQ3 απαντάται επομένως με περιορισμό: τα δεδομένα δεν δείχνουν ότι υψηλότερη συγκεντρωτική retrieval απόδοση συνεπάγεται υψηλότερη lexical ποιότητα με κάθε metric. Δεν υπολογίστηκε correlation coefficient, ούτε έγινε στατιστικός έλεγχος. Τρεις συγκεντρωτικές model τιμές δεν αρκούν για αιτιώδη ισχυρισμό. Η σταθερότητα του LLM και του prompt κάνει τη σύγκριση πιο ελεγχόμενη, αλλά ο encoder αλλάζει το context, το οποίο επηρεάζει και το περιεχόμενο και το μήκος της απάντησης.

Μία πιθανή εξήγηση είναι ότι οι διαφορετικές metrics δίνουν βάρος σε διαφορετικές μορφές αντιστοίχισης με το reference. Η ROUGE-L εξετάζει κοινή υποακολουθία, ενώ η METEOR αξιοποιεί και stemming/WordNet αντιστοιχίσεις [13, 16]. Επιπλέον, ένα relevant document μπορεί να ανακτηθεί χωρίς το συγκεκριμένο chunk που περιέχει την πληρέστερη τεκμηρίωση. Το document-level label δεν εγγυάται ότι όλο το relevant περιεχόμενο πέρασε στο Top-3 context.

Τα raw answers παρέχουν συγκεκριμένα παραδείγματα για ανθρώπινο έλεγχο. Στην q17 το MiniLM-based RAG αναφέρει αποθήκευση «multiple versions of the same passage», ενώ το reference ζητά επαναχρησιμοποίηση αμετάβλητων embeddings και αποθηκευμένου index. Η διατύπωση δεν αποτελεί περιγραφή της υλοποίησης του project. Παρουσιάζεται ως πραγματικό output που χρειάζεται αξιολόγηση, χωρίς να του αποδίδεται πλασματική correctness βαθμολογία. Στην q07 η απάντηση MiniLM τελειώνει με «6. Timing measurements:» στο όριο 96 tokens, παρέχοντας συγκεκριμένη ένδειξη μη ολοκληρωμένης τελευταίας διατύπωσης [24].

Οι περιπτώσεις αυτές δείχνουν γιατί τα automatic scores χρειάζονται συμπληρωματικό έλεγχο. Δεν υπολογίζεται συνολικό ποσοστό hallucinations, επειδή δεν έχει πραγματοποιηθεί συστηματική ανθρώπινη annotation. Η αυτόματη επιτυχία εκτέλεσης μιας ερώτησης δεν σημαίνει ότι η απάντηση είναι ορθή, πλήρης ή grounded.

<a id="section-6-5"></a>

### 6.5 Ποιότητα, χρόνος και πόροι — RQ4

Το MiniLM έχει τον μικρότερο χρόνο για τα 24 chunk embeddings, 0.2486 s, και μέσο query embedding χρόνο 7.4346 ms. Τα αντίστοιχα document timings είναι 0.7614 s για DistilRoBERTa και 1.5752 s για MPNet. Αυτές οι μετρήσεις αποτυπώνουν πραγματικό συμβιβασμό μεταξύ των observed retrieval scores και του κόστους κωδικοποίησης στο συγκεκριμένο CPU setup.

Ο συνολικός RAG χρόνος, όμως, δεν ακολουθεί τη σειρά ταχύτητας του encoder. Το MPNet έχει μέσο total 4.3759 s, έναντι 4.4735 s του MiniLM και 4.6243 s του DistilRoBERTa. Η generation διαρκεί αρκετά δευτερόλεπτα και υπερβαίνει κατά πολύ τον query encoding χρόνο. Διαφορετικά μήκη εισόδου/εξόδου μπορούν να επηρεάσουν αυτό το τμήμα. Χωρίς repeated trials δεν αποδίδεται στατιστική σημαντικότητα στις μικρές διαφορές total timing.

Για επαναλαμβανόμενες ερωτήσεις σε αμετάβλητη συλλογή, η δημιουργία document embeddings είναι κόστος προετοιμασίας και το αποθηκευμένο index επαναχρησιμοποιείται. Επομένως, ο χρόνος αυτός δεν προστίθεται σε κάθε online query. Η συνολική επιλογή εξαρτάται από το πόσο συχνά αλλάζει το corpus και από το αν το ενδιαφέρον είναι η πρώτη θέση, η lexical απάντηση ή ο χρόνος κωδικοποίησης. Η πτυχιακή δεν διαθέτει workload δεδομένα ώστε να υπολογίσει μακροχρόνια οικονομική αποδοτικότητα.

Τα RSS snapshots υποδεικνύουν διαφορετικό process memory footprint μετά το encoding, αλλά δεν είναι peak RAM. Δεν επιτρέπουν απομονωμένη σύγκριση μνήμης μοντέλων ή ασφαλή πρόβλεψη απαιτήσεων για άλλον υπολογιστή. Το API inference cost είναι 0 για όλους. Δεν συγκρίνονται local και API-based λύσεις, αφού καμία API-based λύση δεν αξιολογήθηκε. Κόστος ενέργειας και αγοράς hardware παραμένει μη μετρημένο.

<a id="section-6-6"></a>

### 6.6 Περιορισμοί και απειλές εγκυρότητας

Ο Πίνακας 6.1 συνοψίζει τους περιορισμούς που πρέπει να συνεκτιμώνται με τα ευρήματα.

<a id="table-6-1"></a>

**Πίνακας 6.1 — Κύριοι περιορισμοί και επίδραση στην ερμηνεία.**

| Παράγοντας | Συνέπεια |
| --- | --- |
| 12 documents και 24 development questions | Περιορισμένη κάλυψη· μεγάλες επιδράσεις μεμονωμένων ερωτήσεων |
| Ερωτήσεις γραμμένες με γνώση του corpus | Απουσία ανεξάρτητου held-out ελέγχου |
| Μη καταγεγραμμένος ανεξάρτητος label/reference έλεγχος | Αβεβαιότητα για την εξωτερική ποιότητα του evaluation set |
| Αγγλικό τεχνικό περιεχόμενο | Δεν υποστηρίζεται γλωσσική ή θεματική γενίκευση |
| Κοινό word-based chunking | Πιθανή διάσπαση προτάσεων· δεν εξετάστηκαν άλλα όρια chunks |
| Document-level labels, chunk-level context | Relevant document δεν σημαίνει επαρκές context chunk |
| Ένα μικρό LLM, ένα prompt, Top-3 | Τα συμπεράσματα RAG εξαρτώνται από αυτό το generation setup |
| Ένα reference ανά ερώτηση | Σωστές παραφράσεις μπορεί να έχουν χαμηλό lexical overlap |
| Κενή ανθρώπινη αξιολόγηση | Δεν υπάρχουν systematic correctness/groundedness scores |
| Τέσσερα token-cap flags | Χρειάζεται έλεγχος πιθανής αποκοπής, χωρίς αφαίρεση των outputs |
| Μία χρονική εκτέλεση, χωρίς repeated trials | Δεν υπάρχουν confidence intervals ή stability estimates |
| Flat index 24 chunks και CPU execution | Δεν εξετάστηκε scaling σε μεγάλα indexes ή GPU |

Οι έλεγχοι ακεραιότητας αντιμετωπίζουν σφάλματα όπως λάθος means, αναντίστοιχα references και reversed score directions. Δεν εξαλείφουν τα όρια του ερευνητικού σχεδιασμού. Αντίστοιχα, seed και pinned revisions υποστηρίζουν αναπαραγωγιμότητα, αλλά δεν μετατρέπουν το development set σε ανεξάρτητο benchmark. Η αξία της εργασίας είναι η διαφανής και ελέγξιμη σύγκριση υπό συγκεκριμένες συνθήκες, με σαφή δήλωση των περιορισμών.

<a id="chapter-7"></a>

## Κεφάλαιο 7 — Συμπεράσματα

<a id="section-7-1"></a>

### 7.1 Αντικείμενο και υλοποίηση

Η πτυχιακή εξέτασε την επίδραση διαφορετικών sentence embedding models στη σημασιολογική ανάκτηση και στις απαντήσεις ενός απλού συστήματος RAG. Υλοποιήθηκε modular project Python που καλύπτει φόρτωση δεδομένων, προεπεξεργασία, chunking, δημιουργία embeddings, FAISS indexing, query processing, ανάκτηση context και παραγωγή απάντησης. Η αξιολόγηση περιλαμβάνει ranking metrics, lexical answer metrics και χρόνους εκτέλεσης. Ο σχεδιασμός διατηρήθηκε αρκετά απλός ώστε κάθε στάδιο να μπορεί να ελεγχθεί και να εξηγηθεί ανεξάρτητα.

Συγκρίθηκαν τα `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2` και `sentence-transformers/all-distilroberta-v1`, με Cosine Similarity, Euclidean Distance και Manhattan Distance. Το evaluation set περιλάμβανε 12 αγγλικά documents, 24 chunks και 24 σταθερές ερωτήσεις με references και relevance labels. Στην κύρια RAG σύγκριση χρησιμοποιήθηκε κοινό `Qwen/Qwen2.5-0.5B-Instruct`, ίδιο prompt και Top-3 chunks με Cosine Similarity. Τα 216 retrieval cases και οι 72 RAG απαντήσεις ολοκληρώθηκαν χωρίς failed rows [24].

Η τεχνική συνεισφορά περιλαμβάνει τη διατήρηση των raw αποτελεσμάτων, pinned revisions, input hashes, ακριβών generation ρυθμίσεων και ελέγχων συνέπειας. Οι συγκεντρωτικοί πίνακες μπορούν να συνδεθούν με συγκεκριμένες ερωτήσεις, retrieved contexts και generated answers. Η αναπαραγωγιμότητα επομένως δεν περιορίζεται σε μια εντολή εκτέλεσης: περιλαμβάνει τη δυνατότητα επαλήθευσης του τι μετρήθηκε και υπό ποιες συνθήκες.

<a id="section-7-2"></a>

### 7.2 Απαντήσεις στα ερευνητικά ερωτήματα

**RQ1 — Επιλογή embedding model.** Η επιλογή encoder συνοδεύτηκε από διαφορετικά retrieval αποτελέσματα. Με Cosine Similarity, το DistilRoBERTa παρουσίασε Accuracy@1 0.9167 και MRR 0.9583, έναντι 0.8750/0.9306 για MiniLM και 0.8333/0.9097 για MPNet. Στο συγκεκριμένο σύνολο το DistilRoBERTa τοποθέτησε συχνότερα relevant document πρώτο. Το κοινό Recall@3 0.9792 δείχνει ότι η διαφορά δεν ήταν ίδια σε κάθε κριτήριο. Δεν αποδεικνύεται γενική υπεροχή μιας οικογένειας embeddings σε άλλα corpora.

**RQ2 — Similarity και distance metrics.** Cosine Similarity και Euclidean Distance έδωσαν ίδιες retrieval metrics λόγω της κοινής unit-L2 normalization. Η σύγκρισή τους επιβεβαίωσε τη μαθηματική ισοδυναμία της κατάταξης υπό αυτή τη συνθήκη. Η Manhattan Distance βελτίωσε τη MRR του MiniLM και του MPNet έναντι Cosine Similarity, αλλά μείωσε εκείνη του DistilRoBERTa. Άρα δεν προέκυψε μια metric που να αυξάνει την απόδοση όλων των encoders. Τα συμπεράσματα αφορούν normalized vectors και δεν επεκτείνονται σε άλλο preprocessing.

**RQ3 — Retrieval και RAG answer quality.** Η υψηλότερη retrieval MRR δεν συνοδεύτηκε ομοιόμορφα από υψηλότερο lexical score. Το MPNet είχε υψηλότερο ROUGE-L, 0.2369, παρότι είχε χαμηλότερη Cosine Similarity MRR από το DistilRoBERTa. Το DistilRoBERTa είχε υψηλότερο METEOR, 0.3295. Οι μετρικές επομένως αποτυπώνουν διαφορετικές πλευρές της σύγκρισης με το reference. Τα δεδομένα επιτρέπουν περιγραφική παρατήρηση, χωρίς απόδειξη αιτιότητας ή στατιστικής συσχέτισης. Η ορθότητα και η τεκμηρίωση των απαντήσεων χρειάζονται πρόσθετο ανθρώπινο έλεγχο.

**RQ4 — Ποιότητα, χρόνος και πόροι.** Το MiniLM είχε μικρότερο χρόνο δημιουργίας των 24 document embeddings, 0.2486 s, έναντι 0.7614 s του DistilRoBERTa και 1.5752 s του MPNet. Ο μέσος query encoding χρόνος ήταν επίσης μικρότερος. Η σειρά του συνολικού RAG χρόνου ήταν διαφορετική, επειδή η generation κυριαρχούσε στο online κόστος. Οι τοπικοί encoders δεν είχαν API χρέωση, αλλά απαιτούσαν CPU και RAM. Δεν μετρήθηκαν ενεργειακό κόστος, peak memory ή μακροχρόνιο workload.

Τα τέσσερα ερωτήματα δεν οδηγούν σε έναν ενιαίο «νικητή». Για προτεραιότητα στην πρώτη relevant θέση, η συγκεκριμένη Cosine Similarity εκτέλεση ευνοεί το DistilRoBERTa. Για χαμηλότερο observed encoding χρόνο, τα δεδομένα ευνοούν το MiniLM. Για ROUGE-L του σταθερού RAG setup, υψηλότερο score παρουσιάζει το MPNet. Αυτές είναι διαφορετικές απαιτήσεις και δεν συνδυάζονται σε αυθαίρετο συνολικό αριθμό.

<a id="section-7-3"></a>

### 7.3 Περιορισμοί των συμπερασμάτων

Το evaluation set είναι μικρό και δημιουργήθηκε γνωρίζοντας το corpus. Δεν υπάρχει ανεξάρτητο held-out benchmark ή καταγεγραμμένος έλεγχος συμφωνίας διαφορετικών annotators. Οι διαφορές Accuracy@1 επηρεάζονται αισθητά από μία μόνο ερώτηση. Επιπλέον, οι document labels δεν εξασφαλίζουν ότι τα τρία context chunks περιέχουν όλη την αναγκαία πληροφορία. Τα όρια word-based chunking και η πιθανή επανάληψη chunks αποτελούν μέρος του συγκεκριμένου σχεδιασμού.

Η αξιολόγηση απαντήσεων βασίστηκε σε ένα reference ανά query και σε BLEU, ROUGE και METEOR. Οι μετρικές αυτές δεν είναι πλήρης semantic αξιολόγηση. Η ανθρώπινη αξιολόγηση παραμένει ασυμπλήρωτη και δεν παρουσιάζονται correctness ή groundedness scores. Τέσσερις απαντήσεις έφτασαν το όριο των 96 output tokens και διατηρήθηκαν στα automatic αποτελέσματα. Τα παραδείγματα του Κεφαλαίου 6 αναδεικνύουν την ανάγκη εξέτασης του πραγματικού κειμένου και όχι μόνο των means.

Οι χρόνοι προέρχονται από μία εκτέλεση σε συγκεκριμένο CPU περιβάλλον. Δεν υπάρχουν repeated trials, confidence intervals, GPU tests ή scaling experiments. Τα RSS snapshots δεν περιγράφουν το μέγιστο αποτύπωμα ολόκληρου του RAG. Έτσι, η εργασία παρέχει τεκμηριωμένες τοπικές παρατηρήσεις και μια ελέγξιμη υλοποίηση, χωρίς να προβλέπει την απόδοση σε οποιοδήποτε προσωπικό υπολογιστή ή production σύστημα.

<a id="section-7-4"></a>

### 7.4 Πιθανή μελλοντική εργασία

Η πρώτη προτεραιότητα είναι ο ανθρώπινος έλεγχος του υπάρχοντος evaluation set και των πραγματικών απαντήσεων. Αυτό περιλαμβάνει την επιβεβαίωση relevance labels και references, τη συμπλήρωση του manual template και την εξέταση των token-cap περιπτώσεων. Ο έλεγχος θα βοηθήσει να διακριθούν η σωστή παράφραση, η ελλιπής απάντηση και οι μη υποστηριζόμενοι ισχυρισμοί, χωρίς να συγχέονται με χαμηλό ή υψηλό lexical overlap.

Σε μια επόμενη, χωριστή ερευνητική φάση θα μπορούσαν να εξεταστούν μεγαλύτερα και ανεξάρτητα datasets, διαφορετικά domains ή γλώσσες και περισσότεροι encoders. Άλλες δυνατότητες είναι η σύγκριση διαφορετικών LLMs, semantic answer metrics, hybrid retrieval και reranking. Θα ήταν επίσης χρήσιμη η επανάληψη timing measurements με ελεγχόμενο workload και η αξιολόγηση διαφορετικών chunking επιλογών. Αυτές οι κατευθύνσεις απαιτούν νέο experimental design και δεν υλοποιούνται στην παρούσα φάση.

Η ολοκληρωμένη τεχνική βάση επιτρέπει την υποστήριξη των συμπερασμάτων με συγκεκριμένα αρχεία και μετρήσεις. Η τελική επιλογή embedding model παραμένει συνάρτηση των απαιτήσεων της εφαρμογής και πρέπει να αξιολογείται στο αντίστοιχο περιβάλλον. Το ουσιαστικό αποτέλεσμα της εργασίας είναι η σαφής καταγραφή αυτών των συμβιβασμών, μαζί με τα όρια των δεδομένων που τους στηρίζουν.

<a id="bibliography"></a>

## Βιβλιογραφία

Χρησιμοποιείται ενιαίο αριθμητικό σύστημα παραπομπών `[1]`, `[2]` κ.ο.κ. Η αρίθμηση παραμένει σταθερή σε όλα τα κεφάλαια. Τα papers τεκμηριώνουν τις θεωρητικές έννοιες· οι model cards τα συγκεκριμένα checkpoints· το τεκμήριο [24] τις πραγματικές ρυθμίσεις και μετρήσεις. Οι διαδικτυακές καταχωρίσεις ελέγχθηκαν στις 1 Οκτωβρίου 2026. Για τεκμηρίωση χωρίς δηλωμένο έτος χρησιμοποιείται «χ.χ.», χωρίς εικασία για ημερομηνία δημοσίευσης.

<a id="bibliography-external"></a>

### Ερευνητικές εργασίες και επίσημη τεκμηρίωση

**[1]** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., και Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems 30. [Πρωτογενής καταχώριση arXiv:1706.03762](https://arxiv.org/abs/1706.03762).

**[2]** Devlin, J., Chang, M.-W., Lee, K., και Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT, τόμος 1, σ. 4171–4186. [ACL Anthology](https://aclanthology.org/N19-1423/). DOI: 10.18653/v1/N19-1423.

**[3]** Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., και Stoyanov, V. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. arXiv:1907.11692. [Πρωτογενής καταχώριση](https://arxiv.org/abs/1907.11692).

**[4]** Reimers, N., και Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP-IJCNLP, σ. 3982–3992. [ACL Anthology](https://aclanthology.org/D19-1410/). DOI: 10.18653/v1/D19-1410.

**[5]** Song, K., Tan, X., Qin, T., Lu, J., και Liu, T.-Y. (2020). *MPNet: Masked and Permuted Pre-training for Language Understanding*. Advances in Neural Information Processing Systems 33. [Πρωτογενής καταχώριση arXiv:2004.09297](https://arxiv.org/abs/2004.09297).

**[6]** Sentence Transformers (χ.χ.). *all-MiniLM-L6-v2: Model card*. [Επίσημη model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Το checkpoint της πτυχιακής χρησιμοποιεί revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Οι σημερινές πληροφορίες της γενικής model card δεν αντικαθιστούν την καταγραφή του pinned revision.

**[7]** Sentence Transformers (χ.χ.). *all-mpnet-base-v2: Model card*. [Επίσημη model card](https://huggingface.co/sentence-transformers/all-mpnet-base-v2). Revision πειράματος `e8c3b32edf5434bc2275fc9bab85f82640a19130`.

**[8]** Sentence Transformers (χ.χ.). *all-distilroberta-v1: Model card*. [Επίσημη model card](https://huggingface.co/sentence-transformers/all-distilroberta-v1). Revision πειράματος `842eaed40bee4d61673a81c92d5689a8fed7a09f`.

**[9]** Johnson, J., Douze, M., και Jégou, H. (2017). *Billion-scale similarity search with GPUs*. arXiv:1702.08734. [Πρωτογενής καταχώριση](https://arxiv.org/abs/1702.08734). Χρησιμοποιείται η βιβλιογραφική έκδοση arXiv του 2017· η πτυχιακή δεν πραγματοποιεί GPU ή billion-scale experiments.

**[10]** Faiss contributors (χ.χ.). *MetricType and distances*. [Επίσημο FAISS wiki](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances). Τεκμηρίωση inner product, squared L2, normalization και επιπλέον αποστάσεων.

**[11]** Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., και Kiela, D. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. Advances in Neural Information Processing Systems 33. [Πρωτογενής καταχώριση arXiv:2005.11401](https://arxiv.org/abs/2005.11401).

**[12]** Papineni, K., Roukos, S., Ward, T., και Zhu, W.-J. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation*. ACL, σ. 311–318. [ACL Anthology](https://aclanthology.org/P02-1040/).

**[13]** Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries*. Text Summarization Branches Out, σ. 74–81. [ACL Anthology](https://aclanthology.org/W04-1013/).

**[14]** Banerjee, S., και Lavie, A. (2005). *METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments*. ACL Workshop on Intrinsic and Extrinsic Evaluation Measures for Machine Translation and/or Summarization, σ. 65–72. [ACL Anthology](https://aclanthology.org/W05-0909/).

**[15]** NLTK contributors (χ.χ.). *nltk.translate.bleu_score module*. [Επίσημη τεκμηρίωση](https://www.nltk.org/api/nltk.translate.bleu_score.html). Χρησιμοποιείται για sentence BLEU και `SmoothingFunction().method1`. Η έκδοση του πραγματικού πειράματος είναι NLTK 3.9.2.

**[16]** NLTK contributors (χ.χ.). *nltk.translate.meteor_score module*. [Επίσημη τεκμηρίωση](https://www.nltk.org/api/nltk.translate.meteor_score.html). Η συγκεκριμένη υλοποίηση με WordNet δεν ταυτίζεται αναγκαστικά με κάθε έκδοση του αρχικού METEOR toolkit.

**[17]** Google Research (χ.χ.). *ROUGE scoring: Python implementation*. [Επίσημο repository και README](https://github.com/google-research/google-research/blob/master/rouge/README.md). Στο project χρησιμοποιείται `rouge-score` 0.1.2, με ROUGE-1/ROUGE-L F1 και stemming.

**[18]** Qwen Team (χ.χ.). *Qwen2.5-0.5B-Instruct: Model card*. [Επίσημη model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Revision πειράματος `7ae557604adf67be50417f59c2c2f167def9a775`. Οι πραγματικές generation ρυθμίσεις τεκμηριώνονται από [24], όχι από προτεινόμενες default ρυθμίσεις της card.

**[19]** Abdelazim, H., Tharwat, M., και Mohamed, A. (2023). *Semantic Embeddings for Arabic Retrieval Augmented Generation (ARAG)*. International Journal of Advanced Computer Science and Applications, 14(11). [Σελίδα του εκδότη](https://thesai.org/Publications/ViewPaper?Volume=14&Issue=11&Code=IJACSA&SerialNo=135). DOI: 10.14569/IJACSA.2023.01411135. Προέρχεται από την αρχική βιβλιογραφία του θέματος.

**[20]** Rau, D., Wang, S., Déjean, H., και Clinchant, S. (2024). *Context Embeddings for Efficient Answer Generation in RAG*. arXiv:2407.09252. [Πρωτογενής καταχώριση](https://arxiv.org/abs/2407.09252). Χρησιμοποιείται η έκδοση preprint του 2024, όπως στο αρχικό θέμα. Η καταχώριση αναφέρει μεταγενέστερη δημοσίευση WSDM 2025· δεν αναμειγνύονται οι δύο εκδόσεις στην ίδια βιβλιογραφική εγγραφή.

**[21]** Yang, Y., Cer, D., Ahmad, A., Guo, M., Law, J., Constant, N., Hernandez Abrego, G., Yuan, S., Tar, C., Sung, Y.-h., Strope, B., και Kurzweil, R. (2020). *Multilingual Universal Sentence Encoder for Semantic Retrieval*. ACL System Demonstrations, σ. 87–94. [ACL Anthology](https://aclanthology.org/2020.acl-demos.12/). DOI: 10.18653/v1/2020.acl-demos.12. Η επίσημη conference έκδοση είναι του 2020· το 2019 της αρχικής λίστας δεν χρησιμοποιείται ως έτος αυτής της εγγραφής. Δεν αξιολογήθηκε USE στην πτυχιακή.

**[22]** Sentence Transformers (χ.χ.). *Semantic Search*. [Επίσημη τεκμηρίωση](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html). Πηγή για τη βασική ροή ανεξάρτητης κωδικοποίησης corpus και queries.

**[23]** Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., και Zhou, M. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*. Advances in Neural Information Processing Systems 33. [Πρωτογενής καταχώριση arXiv:2002.10957](https://arxiv.org/abs/2002.10957). Παρέχει το γενικό πλαίσιο της οικογένειας MiniLM· τα χαρακτηριστικά του sentence checkpoint τεκμηριώνονται ειδικά από [6].

<a id="bibliography-internal"></a>

### Εσωτερικό πειραματικό τεκμήριο

**[24]** Υπάρχον project πτυχιακής (2026). *Frozen experimental setup και τελικά raw αποτελέσματα, thesis-final-v1*. Δεν είναι εξωτερική επιστημονική δημοσίευση. Περιλαμβάνει:

- [Frozen configuration](C:/Users/Θύμιος/Desktop/πτηχιακη/final_experiment.json), [README](C:/Users/Θύμιος/Desktop/πτηχιακη/README.md) και snapshots του source code.
- Raw run `20261001T110842_249594Z`: [setup και hardware](C:/Users/Θύμιος/Desktop/πτηχιακη/results/raw/20261001T110842_249594Z/setup.json), [retrieval manifest](C:/Users/Θύμιος/Desktop/πτηχιακη/results/raw/20261001T110842_249594Z/retrieval/manifest.json), [RAG manifest](C:/Users/Θύμιος/Desktop/πτηχιακη/results/raw/20261001T110842_249594Z/rag/manifest.json).
- [Raw retrieval rows](C:/Users/Θύμιος/Desktop/πτηχιακη/results/raw/20261001T110842_249594Z/retrieval/per_query.csv) και [raw RAG answers](C:/Users/Θύμιος/Desktop/πτηχιακη/results/raw/20261001T110842_249594Z/rag/per_question.csv).
- [Retrieval summary](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/retrieval_summary.csv), [RAG summary](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/rag_summary.csv), [overall comparison](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/overall_comparison.csv), [experiment report](C:/Users/Θύμιος/Desktop/πτηχιακη/results/experiment_report.md).

Η περιγραφή του hardware προέρχεται από το run setup. Η τιμή CPU από το Windows registry διευκρινίζει την πιο γενική CPU περιγραφή του retrieval manifest. Δεν πρόκειται για διαφορετικά μηχανήματα. Τα quality scores και οι χρόνοι προέρχονται από το συγκεκριμένο τελικό run· οι παλαιότεροι πίνακες φάσεων δεν χρησιμοποιούνται ως τελικά αποτελέσματα.
