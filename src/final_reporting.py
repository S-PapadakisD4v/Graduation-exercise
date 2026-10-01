"""Validate saved experiment rows and produce the final tables and figures."""
import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from statistics import mean

from run_experiments import write_csv, write_json
from run_rag_experiments import write_manual
from src.evaluation import evaluate_ranking

LABELS = {"sbert": "MiniLM (SBERT)", "mpnet": "MPNet", "roberta": "DistilRoBERTa"}
RETRIEVAL_FIELDS = {"accuracy_at_1": "accuracy_at_1", "recall_at_3": "recall_at_3",
                    "recall_at_5": "recall_at_5", "mrr": "reciprocal_rank",
                    "hit_rate_at_3": "hit_rate_at_3", "avg_search_seconds": "search_seconds",
                    "avg_query_seconds": "query_seconds",
                    "avg_query_embedding_seconds": "query_embedding_seconds",
                    "avg_retrieval_seconds": "retrieval_seconds"}
RAG_FIELDS = {"bleu": "bleu", "rouge_1": "rouge_1", "rouge_l": "rouge_l", "meteor": "meteor",
              "accuracy_at_1": "accuracy_at_1", "hit_rate_at_3": "hit_rate_at_3",
              "recall_at_3": "recall_at_3", "recall_at_5": "recall_at_5", "mrr": "reciprocal_rank",
              "context_document_recall": "context_document_recall",
              "avg_retrieval_seconds": "retrieval_stage_seconds",
              "avg_generation_seconds": "generation_seconds", "avg_total_rag_seconds": "total_rag_seconds"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, field):
    value = float(row[field])
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value in {field}.")
    return value


def close(actual, expected, label):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-8, abs_tol=1e-9):
        raise ValueError(f"Sanity check failed: {label}: {actual} != {expected}.")


def validate(run_dir, metadata, retrieval, rag, retrieval_rows, rag_rows, rankings):
    setup = metadata["setup"]
    questions = json.loads((run_dir / "inputs/data/queries.json").read_text(encoding="utf-8"))
    documents = json.loads((run_dir / "inputs/data/documents.json").read_text(encoding="utf-8"))
    expected_questions = {q["id"]: q for q in questions}
    document_ids = {d["id"] for d in documents}
    models, metrics = setup["models"], setup["retrieval_metrics"]
    expected_r = {(a, m, q) for a in models for m in metrics for q in expected_questions}
    expected_g = {(a, setup["rag_metric"], q) for a in models for q in expected_questions}
    actual_r = [(r["model"], r["metric"], r["query_id"]) for r in retrieval_rows]
    actual_g = [(r["embedding_model"], r["metric"], r["question_id"]) for r in rag_rows]
    if Counter(actual_r) != Counter(expected_r) or Counter(actual_g) != Counter(expected_g):
        raise ValueError("Missing, duplicate or unexpected experiment rows.")
    if Counter((r["model"], r["metric"]) for r in retrieval) != Counter((a, m) for a in models for m in metrics):
        raise ValueError("Invalid retrieval summary groups.")
    if Counter((r["embedding_model"], r["metric"]) for r in rag) != Counter((a, setup["rag_metric"]) for a in models):
        raise ValueError("Invalid RAG summary groups.")
    for relative, expected in setup["input_sha256"].items():
        if hashlib.sha256((run_dir / "inputs" / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input snapshot checksum mismatch: {relative}.")
    for relative, expected in metadata["core_code_sha256"].items():
        if hashlib.sha256((run_dir / "inputs" / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Code snapshot checksum mismatch: {relative}.")
    rm = json.loads((run_dir / "retrieval/manifest.json").read_text(encoding="utf-8"))
    gm = json.loads((run_dir / "rag/manifest.json").read_text(encoding="utf-8"))
    if rm["status"] != "completed" or gm["status"] not in ("completed", "completed_with_errors"):
        raise ValueError("Experiments did not finish.")
    for manifest in (rm, gm):
        for key, relative in (("dataset_sha256", "data/documents.json"), ("queries_sha256", "data/queries.json")):
            if manifest[key] != setup["input_sha256"][relative]:
                raise ValueError(f"Manifest checksum mismatch: {key}.")
    if gm["question_ids"] != metadata["question_ids"] or gm["top_k_chunks"] != 3 or rm["top_k"] != 5:
        raise ValueError("Question order or Top-K mismatch.")
    if rm["models"] != setup["embedding_models"] or gm["embedding_models"] != setup["embedding_models"]:
        raise ValueError("Embedding model/revision mismatch.")
    for manifest in (rm, gm):
        for field in ("seed", "chunk_size_words", "chunk_overlap_words", "batch_size", "cpu_threads"):
            if manifest[field] != setup["config"][field]:
                raise ValueError(f"Experimental parameter mismatch: {field}.")
    for field in ("model_name", "max_new_tokens", "max_input_tokens", "do_sample"):
        if gm["generation"][field] != setup["generation"][field]:
            raise ValueError(f"Generation parameter mismatch: {field}.")
    if gm["generation"]["revision"] != setup["generation"]["model_revision"]:
        raise ValueError("Generation revision mismatch.")
    prompt = (run_dir / "inputs/prompts/rag_prompt.txt").read_text(encoding="utf-8")
    if gm["prompt_template"] != prompt:
        raise ValueError("Prompt template mismatch.")
    chunks = json.loads((run_dir / "retrieval/chunks.json").read_text(encoding="utf-8"))
    chunk_ids = {c["chunk_id"]: c for c in chunks}
    grouped_rankings = {}
    for row in rankings:
        key = (row["model"], row["metric"], row["query_id"])
        grouped_rankings.setdefault(key, []).append(row)
    if set(grouped_rankings) != expected_r or len(rankings) != len(expected_r) * len(documents):
        raise ValueError("Missing full document rankings.")
    for row in retrieval_rows:
        key = (row["model"], row["metric"], row["query_id"])
        q = expected_questions[row["query_id"]]
        if row["query"] != q["query"] or json.loads(row["relevant_document_ids"]) != q["relevant_document_ids"]:
            raise ValueError("Retrieval question or relevance label mismatch.")
        ranked = sorted(grouped_rankings[key], key=lambda r: int(r["document_rank"]))
        ids = [r["document_id"] for r in ranked]
        if set(ids) != document_ids or len(ids) != len(set(ids)):
            raise ValueError("Invalid document ranking.")
        if [int(r["document_rank"]) for r in ranked] != list(range(1, len(documents) + 1)):
            raise ValueError("Invalid document ranks.")
        if ids != json.loads(row["full_document_ranking"]) or ids[:5] != json.loads(row["retrieved_document_ids"]):
            raise ValueError("Saved rankings disagree.")
        scores = [number(r, "score") for r in ranked]
        direction = "higher_is_better" if row["metric"] == "cosine" else "lower_is_better"
        if any(r["score_direction"] != direction for r in ranked):
            raise ValueError("Wrong similarity/distance direction label.")
        if scores != sorted(scores, reverse=row["metric"] == "cosine"):
            raise ValueError("Similarity/distance scores are in the wrong order.")
        for ranked_row in ranked:
            if chunk_ids[ranked_row["best_chunk_id"]]["document_id"] != ranked_row["document_id"]:
                raise ValueError("Best chunk belongs to the wrong document.")
            if int(ranked_row["relevant"]) != int(ranked_row["document_id"] in q["relevant_document_ids"]):
                raise ValueError("Wrong ranked relevance label.")
        for field, value in evaluate_ranking(ids, q["relevant_document_ids"]).items():
            close(row[field], value, field)
        for field in ("query_embedding_seconds", "search_seconds", "retrieval_seconds", "query_seconds"):
            if number(row, field) < 0:
                raise ValueError("Negative timing.")
    for summary in retrieval:
        group = [r for r in retrieval_rows if (r["model"], r["metric"]) == (summary["model"], summary["metric"])]
        if int(summary["query_count"]) != len(group):
            raise ValueError("Wrong retrieval question count.")
        for aggregate, field in RETRIEVAL_FIELDS.items():
            close(summary[aggregate], mean(number(r, field) for r in group), aggregate)
    retrieval_lookup = {(r["model"], r["metric"], r["query_id"]): r for r in retrieval_rows}
    failures = []
    for row in rag_rows:
        q = expected_questions[row["question_id"]]
        if row["question"] != q["query"] or row["reference_answer"] != q["reference_answer"]:
            raise ValueError("RAG question/reference mismatch.")
        if json.loads(row["relevant_document_ids"]) != q["relevant_document_ids"]:
            raise ValueError("RAG relevance label mismatch.")
        if row["generation_model"] != setup["generation"]["model_name"] or row["generation_revision"] != setup["generation"]["model_revision"]:
            raise ValueError("Generation model changed.")
        if row["status"] != "ok":
            if not row["error"].strip():
                raise ValueError("Failed answer has no explanation.")
            failures.append({"model": row["embedding_model"], "question_id": row["question_id"], "error": row["error"]})
            continue
        if not row["generated_answer"].strip() or int(row["actual_top_k"]) != 3:
            raise ValueError("Empty answer or unexpected context size.")
        selected = json.loads(row["retrieved_chunks"])
        if [c["chunk_id"] for c in selected] != json.loads(row["retrieved_chunk_ids"]):
            raise ValueError("RAG chunk ID mismatch.")
        for c in selected:
            original = chunk_ids[c["chunk_id"]]
            if any(c.get(key) != value for key, value in original.items()):
                raise ValueError("RAG chunks differ from the frozen chunks.")
        expected_context = "\n\n".join(f"[{c['chunk_id']}] {c['text']}" for c in selected)
        if row["retrieved_context"] != expected_context:
            raise ValueError("RAG context text mismatch.")
        scores = json.loads(row["retrieval_scores"])
        if scores != sorted(scores, reverse=True):
            raise ValueError("RAG cosine ranking is reversed.")
        comparison = retrieval_lookup[(row["embedding_model"], row["metric"], row["question_id"])]
        for field in ("accuracy_at_1", "recall_at_3", "recall_at_5", "reciprocal_rank"):
            close(row[field], comparison[field], f"RAG vs retrieval {field}")
        for field in ("bleu", "rouge_1", "rouge_l", "meteor", "context_document_recall"):
            if not 0 <= number(row, field) <= 1:
                raise ValueError(f"Invalid answer score: {field}.")
        for field in ("query_embedding_seconds", "retrieval_seconds", "context_seconds",
                      "retrieval_stage_seconds", "generation_seconds", "total_rag_seconds"):
            if number(row, field) < 0:
                raise ValueError("Negative RAG timing.")
    for summary in rag:
        group = [r for r in rag_rows if r["embedding_model"] == summary["embedding_model"]]
        valid = [r for r in group if r["status"] == "ok"]
        if int(summary["question_count"]) != len(group) or int(summary["successful_questions"]) != len(valid):
            raise ValueError("RAG summary counts disagree.")
        if int(summary["failed_questions"]) != len(group) - len(valid):
            raise ValueError("RAG summary failure count disagrees.")
        if int(summary["truncated_answers"]) != sum(r["output_truncated"] == "True" for r in valid):
            raise ValueError("Token-cap flag count disagrees.")
        for aggregate, field in RAG_FIELDS.items():
            if valid:
                close(summary[aggregate], mean(number(r, field) for r in valid), aggregate)
            elif summary[aggregate] != "":
                raise ValueError("Summary must leave metrics empty when every answer failed.")
    return {"status": "passed", "retrieval_rows": len(retrieval_rows), "ranking_rows": len(rankings),
            "rag_rows": len(rag_rows), "rag_failures": failures,
            "checks": ["same question sets and references", "input and manifest hashes", "complete unique rows",
                       "metric means recomputed from raw rows", "relevance labels and full document ranks",
                       "descending cosine / ascending distances", "same chunk contents and context",
                       "RAG retrieval agrees with standalone cosine", "finite scores and nonnegative timings"]}


def markdown(headers, rows):
    def cell(value):
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
                      *["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]])


def save_final_plots(retrieval, rag, output):
    from src.plots import plt
    import numpy as np

    output.mkdir(parents=True, exist_ok=True)
    models = list(LABELS)
    names = [LABELS[a] for a in models]
    cosine = {r["model"]: r for r in retrieval if r["metric"] == "cosine"}
    rag_lookup = {r["embedding_model"]: r for r in rag}
    plot_data = []
    definitions = [
        ("final_accuracy_at_1", "Accuracy@1 by embedding model (cosine)", "Accuracy@1 (0–1)", cosine, "accuracy_at_1", True),
        ("final_mrr", "MRR by embedding model (cosine)", "MRR (0–1)", cosine, "mrr", True),
        ("final_rouge_l", "Answer ROUGE-L F1 (cosine, Top-3 chunks)", "Mean ROUGE-L F1 (0–1)", rag_lookup, "rouge_l", True),
        ("final_meteor", "Answer METEOR (cosine, Top-3 chunks)", "Mean METEOR (0–1)", rag_lookup, "meteor", True),
        ("final_embedding_time", "Embedding creation for 24 chunks", "Elapsed time (seconds)", cosine, "document_embedding_seconds", False),
        ("final_rag_time", "Mean RAG execution time (cosine, Top-3 chunks)", "Seconds per question", rag_lookup, "avg_total_rag_seconds", False),
    ]
    for filename, title, ylabel, lookup, field, unit_interval in definitions:
        values = [number(lookup[a], field) if lookup[a][field] != "" else math.nan for a in models]
        fig, ax = plt.subplots(figsize=(7.4, 4.5))
        bars = ax.bar(names, values, color=["#4878a8", "#e3974b", "#59a14f"], width=0.55)
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set(title=title, xlabel="Embedding model", ylabel=ylabel)
        ax.set_ylim(0, 1.10 if unit_interval else max([v for v in values if math.isfinite(v)] or [1]) * 1.20)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{filename}.{extension}", dpi=220)
        plt.close(fig)
        plot_data.extend({"plot": filename, "model": a, "metric": "cosine", "field": field,
                          "value": lookup[a][field], "status": "measured" if lookup[a][field] != "" else "all answers failed"} for a in models)
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    x = np.arange(len(models))
    for position, metric in enumerate(("cosine", "euclidean", "manhattan")):
        lookup = {r["model"]: r for r in retrieval if r["metric"] == metric}
        values = [number(lookup[a], "mrr") for a in models]
        bars = ax.bar(x + (position - 1) * 0.24, values, width=0.24, label=metric.title())
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        plot_data.extend({"plot": "final_retrieval_by_metric", "model": a, "metric": metric,
                          "field": "mrr", "value": lookup[a]["mrr"], "status": "measured"} for a in models)
    ax.set_xticks(x, names)
    ax.set(title="Retrieval MRR across similarity/distance metrics", xlabel="Embedding model", ylabel="MRR (0–1)", ylim=(0, 1.16))
    ax.legend(loc="upper center", ncols=3)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"final_retrieval_by_metric.{extension}", dpi=220)
    plt.close(fig)
    write_csv(output / "final_plot_data.csv", plot_data)
    return plot_data


def build_report(run_dir: Path, results: Path):
    metadata = json.loads((run_dir / "setup.json").read_text(encoding="utf-8"))
    retrieval = read_csv(run_dir / "retrieval/summary.csv")
    rag = read_csv(run_dir / "rag/summary.csv")
    retrieval_rows = read_csv(run_dir / "retrieval/per_query.csv")
    rag_rows = read_csv(run_dir / "rag/per_question.csv")
    rankings = read_csv(run_dir / "retrieval/rankings.csv")
    checks = validate(run_dir, metadata, retrieval, rag, retrieval_rows, rag_rows, rankings)
    tables = results / "tables"
    summaries = results / "summaries"
    tables.mkdir(parents=True, exist_ok=True)
    summaries.mkdir(parents=True, exist_ok=True)
    for directory in (tables, summaries):
        write_csv(directory / "retrieval_summary.csv", retrieval)
        write_csv(directory / "rag_summary.csv", rag)
    write_json(run_dir / "sanity_checks.json", checks)
    write_json(summaries / "sanity_checks.json", checks)
    write_json(summaries / "latest_run.json", {"raw_run": str(run_dir), "status": "completed_with_errors" if checks["rag_failures"] else "completed"})
    cosine = {r["model"]: r for r in retrieval if r["metric"] == "cosine"}
    rag_lookup = {r["embedding_model"]: r for r in rag}
    overall = []
    for alias in metadata["setup"]["models"]:
        candidates = [r for r in retrieval if r["model"] == alias]
        best = max(candidates, key=lambda r: (number(r, "mrr"), number(r, "accuracy_at_1")))
        tied = [r["metric"] for r in candidates if number(r, "mrr") == number(best, "mrr") and number(r, "accuracy_at_1") == number(best, "accuracy_at_1")]
        g = rag_lookup[alias]
        overall.append({"model": alias, "model_name": cosine[alias]["model_name"],
                        "best_retrieval_metric": " / ".join(tied), "best_accuracy_at_1": best["accuracy_at_1"],
                        "best_mrr": best["mrr"], "rag_metric": "cosine", "cosine_accuracy_at_1": cosine[alias]["accuracy_at_1"],
                        "cosine_mrr": cosine[alias]["mrr"], "rouge_l": g["rouge_l"], "meteor": g["meteor"],
                        "document_embedding_seconds": cosine[alias]["document_embedding_seconds"],
                        "avg_total_rag_seconds": g["avg_total_rag_seconds"], "api_cost": 0,
                        "notes": "Best retrieval selected by MRR then Accuracy@1; RAG uses fixed cosine. Local CPU resources; electricity not measured."})
    write_csv(tables / "overall_comparison.csv", overall)
    write_csv(summaries / "overall_comparison.csv", overall)
    selected_ids = set(metadata["setup"]["manual_question_ids"])
    manual = write_manual([r for r in rag_rows if r["question_id"] in selected_ids], results)
    plot_data = save_final_plots(retrieval, rag, results / "plots")
    for point in plot_data:
        if point["value"] == "":
            continue
        source = (rag_lookup[point["model"]] if point["field"] in ("rouge_l", "meteor", "avg_total_rag_seconds")
                  else next(r for r in retrieval if r["model"] == point["model"] and r["metric"] == point["metric"]))
        close(point["value"], source[point["field"]], "plot source")
    write_json(summaries / "plot_checks.json", {"status": "passed", "data_points": len(plot_data), "plots": 7})
    model_table = markdown(["Model", "Checkpoint", "Dimension", "Input limit (tokens)", "Revision"],
        [[LABELS[a], r["model_name"], r["embedding_dimension"], r["max_input_tokens"], r["model_revision"]] for a, r in cosine.items()])
    retrieval_table = markdown(["Model", "Metric", "Accuracy@1", "Recall@3", "Recall@5", "MRR"],
        [[LABELS[r["model"]], r["metric"], *[number(r, f) for f in ("accuracy_at_1", "recall_at_3", "recall_at_5", "mrr")]] for r in retrieval])
    rag_table = markdown(["Model", "Successful / total", "BLEU", "ROUGE-1 F1", "ROUGE-L F1", "METEOR", "Token-cap flags"],
        [[LABELS[r["embedding_model"]], f"{r['successful_questions']} / {r['question_count']}",
          *[number(r, f) if r[f] != "" else "not available: all failed" for f in ("bleu", "rouge_1", "rouge_l", "meteor")], r["truncated_answers"]] for r in rag])
    timing_table = markdown(["Model", "Load (s)", "24 chunks (s)", "Query embed (ms)", "Cosine retrieval (ms)", "RAG retrieve (s)", "Generation (s)", "RAG total (s)", "RSS after encoding (MiB)"],
        [[LABELS[a], number(cosine[a], "model_load_seconds"), number(cosine[a], "document_embedding_seconds"),
          number(cosine[a], "avg_query_embedding_seconds") * 1000, number(cosine[a], "avg_retrieval_seconds") * 1000,
          *[number(rag_lookup[a], f) if rag_lookup[a][f] != "" else "not available" for f in ("avg_retrieval_seconds", "avg_generation_seconds", "avg_total_rag_seconds")],
          number(cosine[a], "rss_after_document_encoding_mb")] for a in cosine])
    cost_table = markdown(["Model", "Embedding API cost", "Generation API cost", "Hardware / electricity"],
        [[LABELS[a], "0 (local)", "0 (local)", "Local CPU/RAM required; electricity and hardware cost not measured"] for a in cosine])
    for name, description, table in (("models", "Pinned existing encoders; all run locally on CPU.", model_table),
                                    ("retrieval", "Document-level relevance, using the best-ranked chunk per document.", retrieval_table),
                                    ("rag", "Mean sentence scores on successful answers; cosine and Top-3 chunks fixed.", rag_table),
                                    ("execution_times", "Observed warm-pass timings; loading and scoring excluded from per-question RAG totals.", timing_table),
                                    ("cost", "No external embedding or generation API requests.", cost_table)):
        (tables / f"{name}.md").write_text(f"{description}\n\n{table}\n", encoding="utf-8")
    gmanifest = json.loads((run_dir / "rag/manifest.json").read_text(encoding="utf-8"))
    best_retrieval = max(retrieval, key=lambda r: number(r, "mrr"))
    valid_g = [r for r in rag if int(r["successful_questions"]) > 0]
    observations = [f"Το {LABELS[best_retrieval['model']]} ({best_retrieval['metric']}) έχει το υψηλότερο MRR ({number(best_retrieval, 'mrr'):.4f}) στο συγκεκριμένο σύνολο."]
    if valid_g:
        for field, label in (("rouge_l", "ROUGE-L"), ("meteor", "METEOR")):
            best = max(valid_g, key=lambda r: number(r, field))
            observations.append(f"Το {LABELS[best['embedding_model']]} έχει το υψηλότερο μέσο {label} ({number(best, field):.4f}) στις συγκεκριμένες ερωτήσεις.")
    fastest = min(cosine.values(), key=lambda r: number(r, "document_embedding_seconds"))
    observations.append(f"Το {LABELS[fastest['model']]} χρειάστηκε τον μικρότερο μετρημένο χρόνο για τα 24 chunk embeddings ({number(fastest, 'document_embedding_seconds'):.4f} s).")
    observations.extend(["Cosine και Euclidean δίνουν τις ίδιες μετρικές ανάκτησης εδώ. Με unit-L2 vectors ισχύει d² = 2 − 2·cosine· δεν αποτελούν ανεξάρτητη ένδειξη υπεροχής.",
                         "Τα numerical scores cosine/Euclidean/Manhattan έχουν διαφορετικές κλίμακες και δεν συγκρίνονται απευθείας."])
    truncated = sum(int(r["truncated_answers"]) for r in rag)
    observations.append(f"{truncated} απαντήσεις έφτασαν το όριο των 96 output tokens (token-cap flags). Ελέγχονται χειροκίνητα για πιθανή αποκοπή.")
    failures_text = "Καμία αποτυχημένη γραμμή πειράματος." if not checks["rag_failures"] else json.dumps(checks["rag_failures"], ensure_ascii=False, indent=2)
    hardware = metadata["hardware"]
    report = f"""# Final experiment report

## Experimental Setup

- Dataset: 12 χειροποίητα αγγλικά documents (`data/documents.json`), 24 chunks, 24 υπάρχουσες ερωτήσεις με references και document relevance labels.
- Version: `{metadata['setup']['experiment_name']}`· hashes και πλήρη input snapshots στο raw run `{run_dir.name}`.
- Preprocessing: NFKC και normalization κενών· διατήρηση πεζών/κεφαλαίων και στίξης. Chunk size 80 λέξεις, overlap 20 λέξεις.
- Retrieval: 3 encoders × 3 metrics × 24 questions = 216 γραμμές· Top-5 διαφορετικά documents, MRR στο πλήρες ranking των 12 documents.
- RAG: 3 encoders × cosine × 24 questions = 72 απαντήσεις· context ακριβώς τα πρώτα 3 chunks, πιθανώς από το ίδιο document.
- Generation: `{gmanifest['generation']['model_name']}`, revision `{gmanifest['generation']['revision']}`· CPU float32, greedy, do_sample=false, num_beams=1, max_new_tokens=96, max_input_tokens=1536. Ίδιο prompt/chat template σε όλες τις ερωτήσεις.
- Seed 42, CPU threads 2, batch size 16, unit-L2 embeddings για όλες τις μετρικές.
- Hardware: {hardware['cpu']}; {hardware['logical_cpu_count']} logical CPUs; {hardware['ram_gib']:.2f} GiB RAM; Python {hardware['python']}; GPU: {hardware['gpu']}.
- Εξαρτήσεις: pinned `requirements-lock.txt`, package versions και WordNet version/hash στα manifests.
- Καμία αλλαγή μοντέλων, δεδομένων, prompt ή παραμέτρων κατά την εκτέλεση. Η κύρια RAG σύγκριση κρατά cosine σταθερό για να μεταβάλλεται μόνο ο encoder.

{model_table}

## Retrieval Results

{retrieval_table}

Accuracy@1 = σωστό πρώτο document. Recall@K = ποσοστό των labeled relevant documents μέσα στα πρώτα K διαφορετικά documents. MRR = μέσος αντίστροφος της πρώτης σχετικής θέσης σε όλο το ranking. Τα labels είναι document-level, όχι επιμέρους gold chunks.

## RAG Results

{rag_table}

BLEU: mean sentence BLEU-4, lowercase Treebank tokens, smoothing method1. ROUGE-1/L: F1 με Porter stemming. METEOR: NLTK με stemming και WordNet synonyms. Όλα στην κλίμακα 0–1. Μετρούν κυρίως lexical overlap· δεν αποδεικνύουν correctness ή groundedness. Failed rows διατηρούνται και εξαιρούνται από means με εμφανή counts.

Manual evaluation: `{manual.relative_to(results).as_posix()}`, 8 σταθερές ερωτήσεις × 3 μοντέλα = 24 γραμμές, κενά correctness/relevance/groundedness/notes. Το πλήρες template των 72 γραμμών παραμένει στον raw φάκελο RAG.

## Performance

{timing_table}

Μία πλήρης deterministic εκτέλεση ανά μοντέλο, ένα encoder warmup και ένα search warmup. Τα query means αφορούν 24 ερωτήσεις, όχι επαναλαμβανόμενα trials της ίδιας ερώτησης. Οι χρόνοι είναι παρατηρήσεις αυτού του μηχανήματος, όχι στατιστικά τεκμηριωμένες διαφορές. Χωρίς αποδεδειγμένη αστάθεια δεν επαναλήφθηκε η ακριβή παραγωγή απαντήσεων.

Retrieval (standalone) = FAISS search, result conversion και document deduplication, χωρίς query encoding. RAG retrieval = query encoding + retrieval + context preparation. RAG total = online pipeline χωρίς model/index loading και χωρίς answer scoring. Οι δύο στήλες retrieval έχουν διαφορετικό scope. Loading encoders περιλαμβάνει runtime imports· το κοινό LLM φορτώθηκε μία φορά σε {gmanifest['generation_model_load_seconds']:.4f} s. Μήκος απάντησης και prompt επηρεάζουν generation time. RSS είναι snapshots του process, όχι peak memory ή απομονωμένη μνήμη μοντέλου.

## Cost

{cost_table}

API requests για embeddings/generation: 0. API cost: 0. Electricity/hardware cost: not measured.

## Main Observations

{chr(10).join('- ' + observation for observation in observations)}

Το dataset είναι μικρό και χειροποίητο, με ερωτήσεις ανάπτυξης που γράφτηκαν γνωρίζοντας το corpus. Δεν είναι ανεξάρτητο held-out benchmark. Τα αποτελέσματα δεν γενικεύονται σε άλλα domains ή γλώσσες. Το μικρό Qwen μπορεί να παράγει unsupported facts ακόμη και με σωστή ανάκτηση· απαιτείται η προβλεπόμενη ανθρώπινη αξιολόγηση.

## Validation and failures

Sanity checks: passed· {checks['retrieval_rows']} retrieval rows, {checks['ranking_rows']} document-rank rows, {checks['rag_rows']} RAG rows. Means, labels, references, directions, hashes και plot sources ελέγχθηκαν αυτομάτως.

{failures_text}

## Artifacts and reproduction

`python run_final_experiments.py` δημιουργεί νέο raw run και ενημερώνει summaries/tables/plots/report. `python run_final_experiments.py --report-only results/raw/{run_dir.name}` αναδημιουργεί τα artifacts χωρίς inference. Τα προηγούμενα raw runs διατηρούνται. Το επισημασμένο manual CSV προστατεύεται από overwrite.

Tables: `tables/retrieval_summary.csv`, `tables/rag_summary.csv`, `tables/overall_comparison.csv` και πέντε Markdown tables. Overall comparison επιλέγει retrieval metric με MRR και έπειτα Accuracy@1, διατηρεί ισοπαλίες και δηλώνει χωριστά το σταθερό cosine του RAG. Δεν υπολογίζεται συνολικό score.

Plots: επτά `plots/final_*.png` και αντίστοιχα PDF· ακριβή δεδομένα στο `plots/final_plot_data.csv`. Τα Accuracy@1/MRR model plots χρησιμοποιούν cosine· το grouped MRR plot παρουσιάζει όλες τις μετρικές.
"""
    (results / "experiment_report.md").write_text(report, encoding="utf-8")
    # Keep a report and final artifacts with each raw run, so later runs cannot erase them.
    archive = run_dir / "final_artifacts"
    archive.mkdir(exist_ok=True)
    for directory in (tables, summaries):
        shutil.copytree(directory, archive / directory.name, dirs_exist_ok=True)
    archived_plots = archive / "plots"
    archived_plots.mkdir(exist_ok=True)
    for path in (results / "plots").glob("final_*"):
        shutil.copyfile(path, archived_plots / path.name)
    shutil.copyfile(results / "experiment_report.md", archive / "experiment_report.md")
    shutil.copyfile(manual, archive / "manual_evaluation.csv")
    shutil.copyfile(Path(__file__), archive / "reporting_source.py")
    # Never overwrite a source snapshot covered by the original code hashes.
    reporting_snapshot = run_dir / "inputs/src/final_reporting.py"
    if not reporting_snapshot.exists():
        shutil.copyfile(Path(__file__), reporting_snapshot)
    print(f"Sanity checks passed; {len(retrieval_rows)} retrieval rows, {len(rag_rows)} RAG rows, {len(checks['rag_failures'])} failures.")
    return checks
