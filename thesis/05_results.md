# Κεφάλαιο 5 — Πειραματικά αποτελέσματα

## 5.1 Πειραματικές συνθήκες

Παρουσιάζονται μόνο τα αποτελέσματα του τελικού run `20261001T110842_249594Z` [24]. Χρησιμοποιήθηκαν 12 documents, 24 chunks και οι ίδιες 24 ερωτήσεις. Το retrieval σκέλος περιλαμβάνει εννέα συνδυασμούς encoder και metric. Το RAG περιλαμβάνει τρεις encoders με σταθερό Cosine Similarity, Top-3 chunks και κοινό `Qwen/Qwen2.5-0.5B-Instruct`.

Οι 216 retrieval γραμμές, οι 2.592 document-rank γραμμές και οι 72 RAG γραμμές πέρασαν τους ελέγχους ακεραιότητας. Δεν υπάρχουν αποτυχημένες περιπτώσεις ή κενά quality scores. Οι final CSV πίνακες συμφωνούν με τα αρχειοθετημένα artifacts του raw run. Οι τιμές των πινάκων στρογγυλοποιούνται σε τέσσερα δεκαδικά, ενώ οι ετικέτες των γραφημάτων σε τρία· τα CSV διατηρούν την πλήρη ακρίβεια. Οι χρονικές μονάδες δηλώνονται χωριστά.

## 5.2 Retrieval results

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

## 5.3 Σύγκριση embedding models με Cosine Similarity

Για ευθεία σύγκριση με το RAG παρουσιάζονται και δύο model plots με σταθερό Cosine Similarity.

**Σχήμα 5.1 — Accuracy@1 ανά embedding model, με Cosine Similarity.**

![final_accuracy_at_1.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_accuracy_at_1.png)

Στο Σχήμα 5.1, οι στήλες αντιστοιχούν σε 0.8750, 0.8333 και 0.9167 για MiniLM, MPNet και DistilRoBERTa. Η απόσταση μεταξύ των τιμών αποτυπώνει διαφορετικό πλήθος επιτυχιών πρώτης θέσης, χωρίς να δηλώνει στατιστική σημαντικότητα.

**Σχήμα 5.2 — MRR ανά embedding model, με Cosine Similarity.**

![final_mrr.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_mrr.png)

Στο Σχήμα 5.2, η MRR ακολουθεί την ίδια σειρά encoders ως προς το ύψος των scores: DistilRoBERTa 0.9583, MiniLM 0.9306 και MPNet 0.9097. Επειδή υπολογίζεται στο πλήρες document ranking, λαμβάνει υπόψη και τη θέση του πρώτου relevant document όταν αυτό δεν είναι πρώτο.

## 5.4 Σύγκριση distance metrics

Cosine Similarity και Euclidean Distance εμφανίζουν ίδιες retrieval metrics για κάθε encoder. Η συμφωνία αναμένεται λόγω της κοινής unit-L2 normalization και δεν αποτελεί δεύτερο ανεξάρτητο πείραμα με διαφορετική γεωμετρική κατάταξη. Δεν συγκρίνονται οι raw αριθμοί των scores των δύο metrics.

Η Manhattan Distance δίνει Accuracy@1 0.8750 και MRR 0.9375 και στους τρεις encoders. Για MiniLM η MRR αυξάνεται από 0.9306 σε 0.9375, χωρίς αλλαγή της Accuracy@1. Για MPNet αυξάνονται Accuracy@1 και MRR σε σχέση με Cosine Similarity. Για DistilRoBERTa μειώνονται από 0.9167/0.9583 σε 0.8750/0.9375. Το εύρημα περιορίζεται στη συγκεκριμένη κανονικοποίηση και στα υπάρχοντα queries.

**Σχήμα 5.3 — MRR ανά encoder και distance/similarity metric.**

![final_retrieval_by_metric.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_retrieval_by_metric.png)

Το Σχήμα 5.3 απεικονίζει τις εννέα τιμές MRR του Πίνακα 5.1. Οι Manhattan Distance στήλες είναι 0.9375, ενώ οι Cosine Similarity/Euclidean Distance στήλες είναι 0.9306 για MiniLM, 0.9097 για MPNet και 0.9583 για DistilRoBERTa. Δεν απεικονίζει raw distances.

## 5.5 RAG answer evaluation

**Πίνακας 5.2 — Μέσοι answer scores, με ίδιο LLM, Cosine Similarity και Top-3 chunks.**

| Model | Successful / total | BLEU | ROUGE-1 F1 | ROUGE-L F1 | METEOR | Token-cap flags |
| --- | --- | --- | --- | --- | --- | --- |
| MiniLM (SBERT) | 24 / 24 | 0.0477 | 0.2851 | 0.2206 | 0.3142 | 2 |
| MPNet | 24 / 24 | 0.0547 | 0.2944 | 0.2369 | 0.3223 | 1 |
| DistilRoBERTa | 24 / 24 | 0.0393 | 0.2925 | 0.2208 | 0.3295 | 1 |

Πηγή: [rag_summary.csv](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/rag_summary.csv).

Στον Πίνακα 5.2, το MPNet έχει τον υψηλότερο μέσο BLEU, 0.0547, ROUGE-1 F1, 0.2944, και ROUGE-L F1, 0.2369. Το DistilRoBERTa έχει την υψηλότερη METEOR, 0.3295. Επομένως, οι answer metrics δεν κατατάσσουν ομοιόμορφα τους encoders. Το DistilRoBERTa έχει υψηλότερη retrieval MRR, αλλά χαμηλότερο ROUGE-L από το MPNet.

Το μέσο context document recall, υπολογισμένο μόνο από τα τρία πραγματικά context chunks, είναι 0.9375 για MiniLM και MPNet και 0.9792 για DistilRoBERTa. Αυτή η ποσότητα διαφέρει από το document-level Recall@3 του Πίνακα 5.1, επειδή το context μπορεί να περιέχει δύο chunks του ίδιου document.

**Σχήμα 5.4 — Μέσο ROUGE-L F1 των RAG απαντήσεων.**

![final_rouge_l.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_rouge_l.png)

Το Σχήμα 5.4 δείχνει MiniLM 0.2206, MPNet 0.2369 και DistilRoBERTa 0.2208. Οι τιμές αφορούν lexical overlap με ένα reference ανά ερώτηση και δεν αποτελούν ποσοστό ορθών απαντήσεων.

**Σχήμα 5.5 — Μέσο METEOR των RAG απαντήσεων.**

![final_meteor.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_meteor.png)

Στο Σχήμα 5.5, οι τιμές είναι 0.3142, 0.3223 και 0.3295 αντίστοιχα. Η υψηλότερη τιμή του DistilRoBERTa αφορά αυτή τη συγκεκριμένη metric. Δεν υποκαθιστά έλεγχο correctness ή groundedness.

## 5.6 Performance και execution time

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

**Σχήμα 5.6 — Χρόνος δημιουργίας embeddings για τα 24 chunks.**

![final_embedding_time.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_embedding_time.png)

Το Σχήμα 5.6 παρουσιάζει τις 0.2486, 1.5752 και 0.7614 s του αντίστοιχου πεδίου του retrieval summary. Δεν περιλαμβάνει model loading ή query processing.

**Σχήμα 5.7 — Μέσος συνολικός χρόνος RAG ανά ερώτηση.**

![final_rag_time.png](C:/Users/Θύμιος/Desktop/πτηχιακη/results/plots/final_rag_time.png)

Το Σχήμα 5.7 παρουσιάζει τις 4.4735, 4.3759 και 4.6243 s του RAG summary. Εξαιρεί loading και answer scoring. Το μήκος prompt και generated answer επηρεάζει τον χρόνο generation, επομένως το γράφημα δεν μετρά απομονωμένα την ταχύτητα των embeddings.

## 5.7 Κόστος και συνδυαστική παρουσίαση

**Πίνακας 5.4 — Διαθέσιμα στοιχεία κόστους.**

| Model | Embedding API cost | Generation API cost | Hardware / electricity |
| --- | --- | --- | --- |
| MiniLM (SBERT) | 0 (local) | 0 (local) | Local CPU/RAM required; electricity and hardware cost not measured |
| MPNet | 0 (local) | 0 (local) | Local CPU/RAM required; electricity and hardware cost not measured |
| DistilRoBERTa | 0 (local) | 0 (local) | Local CPU/RAM required; electricity and hardware cost not measured |

Πηγή: configurations και final cost table [24]. Όλα τα inference μοντέλα είναι τοπικά και έγιναν μηδενικές κλήσεις embedding/generation API. Το μηδενικό API cost δεν ισοδυναμεί με μηδενικό συνολικό λειτουργικό κόστος. Κατανάλωση ηλεκτρικής ενέργειας και κόστος hardware δεν μετρήθηκαν.

**Πίνακας 5.5 — Overall comparison χωρίς ενιαίο συνολικό score.**

| Model | Selected retrieval metric | Selected Accuracy@1 | Selected MRR | RAG metric | ROUGE-L | METEOR | Embeddings (s) | RAG (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM (SBERT) | Manhattan Distance | 0.8750 | 0.9375 | Cosine Similarity | 0.2206 | 0.3142 | 0.2486 | 4.4735 |
| MPNet | Manhattan Distance | 0.8750 | 0.9375 | Cosine Similarity | 0.2369 | 0.3223 | 1.5752 | 4.3759 |
| DistilRoBERTa | Cosine Similarity / Euclidean Distance | 0.9167 | 0.9583 | Cosine Similarity | 0.2208 | 0.3295 | 0.7614 | 4.6243 |

Πηγή: [overall_comparison.csv](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/overall_comparison.csv). Τα API costs όλων των γραμμών είναι 0, όπως στον Πίνακα 5.4.

Στον Πίνακα 5.5, η επιλεγμένη retrieval metric προκύπτει από MRR και κατόπιν Accuracy@1. Για MiniLM και MPNet είναι Manhattan Distance, ενώ για DistilRoBERTa υπάρχει ισοπαλία Cosine Similarity/Euclidean Distance. Οι answer scores του ίδιου πίνακα προέρχονται πάντοτε από Cosine Similarity RAG. Δεν αποτελούν αποτελέσματα RAG με Manhattan Distance. Ο πίνακας παρουσιάζει χωριστές επιδόσεις και δεν αθροίζει ετερογενείς μετρικές.

## 5.8 Ανθρώπινη αξιολόγηση και περιπτώσεις ορίου

Το final manual template περιλαμβάνει 24 εγγραφές, αλλά οι correctness, relevance και groundedness βαθμολογίες παραμένουν κενές. Δεν υπάρχει διαθέσιμη ανθρώπινη αξιολόγηση για παρουσίαση. Οι τέσσερις token-cap περιπτώσεις είναι MiniLM/q07, MiniLM/q11, MPNet/q11 και DistilRoBERTa/q11. Διατηρούνται στα raw δεδομένα και περιλαμβάνονται στα automatic means. Το flag σημαίνει ότι έφτασαν τα 96 output tokens, όχι ότι έχει αποδειχθεί αποκοπή ή αποτυχία.

[TO BE COMPLETED: συμπλήρωση και τεκμηρίωση της ανθρώπινης αξιολόγησης του manual_evaluation.csv, με στοιχεία αξιολογητή και κριτήρια· έλεγχος των τεσσάρων token-cap περιπτώσεων, με την q07 από το raw αρχείο επειδή δεν ανήκει στο manual subset.]
