from pathlib import Path

from src.plots import plt
import numpy as np


def save_rag_plots(rows: list[dict], directory: Path) -> None:
    rows = [row for row in rows if row["successful_questions"]]
    if not rows:
        return
    directory.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(row["embedding_model"] for row in rows))
    metrics = list(dict.fromkeys(row["metric"] for row in rows))
    positions = np.arange(len(models))
    width = 0.8 / len(metrics)
    colors = {"cosine": "#2563eb", "euclidean": "#059669", "manhattan": "#d97706"}
    for field, title, ylabel, filename in [
        ("rouge_l", "Mean answer ROUGE-L F1", "ROUGE-L F1 (0-1)", "rag_rouge.png"),
        ("meteor", "Mean answer METEOR", "METEOR (0-1)", "rag_meteor.png"),
        ("avg_total_rag_seconds", "Mean end-to-end RAG time (setup excluded)", "Time per question (seconds)", "rag_total_time.png"),
    ]:
        fig, axis = plt.subplots(figsize=(8, 4.8))
        for number, metric in enumerate(metrics):
            values = [next((row[field] for row in rows if row["embedding_model"] == model and row["metric"] == metric), np.nan)
                      for model in models]
            axis.bar(positions + (number - (len(metrics) - 1) / 2) * width, values,
                     width=width, label=metric, color=colors[metric])
        axis.set_xticks(positions, models)
        axis.set_xlabel("Embedding model")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        if field != "avg_total_rag_seconds":
            axis.set_ylim(0, 1)
        axis.legend(title="Retrieval metric", loc="upper left", bbox_to_anchor=(1, 1))
        fig.tight_layout()
        fig.savefig(directory / filename, dpi=200)
        plt.close(fig)

    if max(row["context_document_recall"] for row in rows) - min(row["context_document_recall"] for row in rows) < 1e-9:
        (directory / "rag_retrieval_vs_quality.png").unlink(missing_ok=True)
        return
    fig, axis = plt.subplots(figsize=(8, 5))
    markers = {"sbert": "o", "mpnet": "s", "roberta": "^"}
    for row in rows:
        axis.scatter(row["context_document_recall"], row["rouge_l"],
                     color=colors[row["metric"]], marker=markers[row["embedding_model"]],
                     s=80, alpha=0.7, label=f"{row['embedding_model']} / {row['metric']}")
    axis.set_title("Retrieved context evidence vs answer overlap")
    axis.set_xlabel("Mean document recall in the supplied Top-K chunks")
    axis.set_ylabel("Mean answer ROUGE-L F1")
    axis.set_xlim(-0.03, 1.03)
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    fig.tight_layout()
    fig.savefig(directory / "rag_retrieval_vs_quality.png", dpi=200)
    plt.close(fig)
