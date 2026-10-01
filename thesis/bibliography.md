# Βιβλιογραφία

Χρησιμοποιείται ενιαίο αριθμητικό σύστημα παραπομπών `[1]`, `[2]` κ.ο.κ. Η αρίθμηση παραμένει σταθερή σε όλα τα κεφάλαια. Τα papers τεκμηριώνουν τις θεωρητικές έννοιες· οι model cards τα συγκεκριμένα checkpoints· το τεκμήριο [24] τις πραγματικές ρυθμίσεις και μετρήσεις. Οι διαδικτυακές καταχωρίσεις ελέγχθηκαν στις 1 Οκτωβρίου 2026. Για τεκμηρίωση χωρίς δηλωμένο έτος χρησιμοποιείται «χ.χ.», χωρίς εικασία για ημερομηνία δημοσίευσης.

## Ερευνητικές εργασίες και επίσημη τεκμηρίωση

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

## Εσωτερικό πειραματικό τεκμήριο

**[24]** Υπάρχον project πτυχιακής (2026). *Frozen experimental setup και τελικά raw αποτελέσματα, thesis-final-v1*. Δεν είναι εξωτερική επιστημονική δημοσίευση. Περιλαμβάνει:

- [Frozen configuration](C:/Users/Θύμιος/Desktop/πτηχιακη/final_experiment.json), [README](C:/Users/Θύμιος/Desktop/πτηχιακη/README.md) και snapshots του source code.
- Raw run `20261001T110842_249594Z`: [setup και hardware](C:/Users/Θύμιος/Desktop/πτηχιακη/results/raw/20261001T110842_249594Z/setup.json), [retrieval manifest](C:/Users/Θύμιος/Desktop/πτηχιακη/results/raw/20261001T110842_249594Z/retrieval/manifest.json), [RAG manifest](C:/Users/Θύμιος/Desktop/πτηχιακη/results/raw/20261001T110842_249594Z/rag/manifest.json).
- [Raw retrieval rows](C:/Users/Θύμιος/Desktop/πτηχιακη/results/raw/20261001T110842_249594Z/retrieval/per_query.csv) και [raw RAG answers](C:/Users/Θύμιος/Desktop/πτηχιακη/results/raw/20261001T110842_249594Z/rag/per_question.csv).
- [Retrieval summary](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/retrieval_summary.csv), [RAG summary](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/rag_summary.csv), [overall comparison](C:/Users/Θύμιος/Desktop/πτηχιακη/results/tables/overall_comparison.csv), [experiment report](C:/Users/Θύμιος/Desktop/πτηχιακη/results/experiment_report.md).

Η περιγραφή του hardware προέρχεται από το run setup. Η τιμή CPU από το Windows registry διευκρινίζει την πιο γενική CPU περιγραφή του retrieval manifest. Δεν πρόκειται για διαφορετικά μηχανήματα. Τα quality scores και οι χρόνοι προέρχονται από το συγκεκριμένο τελικό run· οι παλαιότεροι πίνακες φάσεων δεν χρησιμοποιούνται ως τελικά αποτελέσματα.
