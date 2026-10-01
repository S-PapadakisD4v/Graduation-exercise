# Περίληψη

Η επιλογή sentence embeddings επηρεάζει ποια αποσπάσματα ανακτώνται για μια ερώτηση και ποια πληροφορία διατίθεται σε ένα σύστημα Retrieval-Augmented Generation (RAG). Η παρούσα πτυχιακή εξετάζει αυτή την επίδραση μέσα από ένα απλό, τοπικά εκτελούμενο σύστημα, με κοινά δεδομένα και σταθερές παραμέτρους. Στόχος είναι η ελέγξιμη σύγκριση της ανάκτησης, της ποιότητας των παραγόμενων απαντήσεων και του χρόνου εκτέλεσης.

Συγκρίνονται τρία checkpoints της βιβλιοθήκης Sentence Transformers: το MiniLM (SBERT), `sentence-transformers/all-MiniLM-L6-v2`, το MPNet, `sentence-transformers/all-mpnet-base-v2`, και το DistilRoBERTa, `sentence-transformers/all-distilroberta-v1`. Το σύνολο δεδομένων περιλαμβάνει 12 αγγλικά κείμενα και 24 σταθερές ερωτήσεις με reference answers και document-level relevance labels. Μετά από βασική προεπεξεργασία, τα κείμενα χωρίζονται σε 24 chunks έως 80 λέξεων, με επικάλυψη 20 λέξεων. Τα embeddings κανονικοποιούνται σε μοναδιαίο μήκος και αποθηκεύονται σε εξαντλητικά FAISS indexes.

Η ανάκτηση εξετάζεται με Cosine Similarity, Euclidean Distance και Manhattan Distance, χρησιμοποιώντας Accuracy@1, Recall@3, Recall@5 και MRR στο πλήρες document ranking. Στο RAG διατηρούνται σταθερά η Cosine Similarity, τα τρία πρώτα chunks, το prompt και ο τοπικός generator `Qwen/Qwen2.5-0.5B-Instruct`, με greedy decoding. Οι 72 παραγόμενες απαντήσεις αξιολογούνται με μέσο sentence BLEU-4, ROUGE-1/ROUGE-L F1 και METEOR. Καταγράφονται επίσης χρόνοι κωδικοποίησης, ανάκτησης και παραγωγής.

Με Cosine Similarity, το DistilRoBERTa εμφανίζει την υψηλότερη Accuracy@1, 0.9167, και MRR, 0.9583. Η Euclidean Distance δίνει τις ίδιες μετρικές ανάκτησης λόγω της κοινής κανονικοποίησης. Στις απαντήσεις RAG, το MPNet έχει το υψηλότερο ROUGE-L F1, 0.2369, ενώ το DistilRoBERTa την υψηλότερη METEOR, 0.3295. Το MiniLM (SBERT) απαιτεί τον μικρότερο μετρημένο χρόνο δημιουργίας των 24 chunk embeddings, 0.2486 δευτερόλεπτα.

Τα αποτελέσματα αναδεικνύουν διαφορετικούς συμβιβασμούς ανά κριτήριο, χωρίς έναν γενικά ανώτερο encoder. Η υψηλότερη απόδοση ανάκτησης δεν συνοδεύεται ομοιόμορφα από υψηλότερες μετρικές απάντησης. Τα συμπεράσματα περιορίζονται στο μικρό σύνολο ανάπτυξης και στη συγκεκριμένη εκτέλεση σε CPU. Δεν υπάρχει ανεξάρτητο held-out benchmark, στατιστικός έλεγχος ή συμπληρωμένη ανθρώπινη αξιολόγηση. Οι αυτόματες μετρικές δεν αποδεικνύουν την ορθότητα ή την τεκμηρίωση κάθε απάντησης.

**Λέξεις-κλειδιά:** Retrieval-Augmented Generation (RAG), sentence embeddings, semantic retrieval, Sentence Transformers, FAISS, semantic similarity, αξιολόγηση ανάκτησης.
