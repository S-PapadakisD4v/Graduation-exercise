from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_plots(rows: list[dict], directory: Path) -> None:
    if not rows:
        raise ValueError("Cannot plot empty experiment results.")
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    models = list(dict.fromkeys(row["model"] for row in rows))
    metrics = list(dict.fromkeys(row["metric"] for row in rows))
    lookup = {(row["model"], row["metric"]): row for row in rows}
    colors = {"cosine": "#2563eb", "euclidean": "#059669", "manhattan": "#d97706"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    fields = [("accuracy_at_1", "Accuracy@1"), ("recall_at_3", "Recall@3"), ("mrr", "MRR")]
    positions = np.arange(len(models))
    width = 0.8 / len(metrics)
    for axis, (field, label) in zip(axes, fields):
        for number, metric in enumerate(metrics):
            values = [lookup[(model, metric)][field] for model in models]
            axis.bar(positions + (number - (len(metrics) - 1) / 2) * width, values,
                     width=width, label=metric, color=colors[metric])
        axis.set_title(label)
        axis.set_xticks(positions, models)
        axis.set_xlabel("Embedding model")
        axis.set_ylim(0, 1.12)
        axis.set_yticks(np.linspace(0, 1, 6))
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Retrieval score (0-1)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=len(metrics))
    fig.suptitle(f"Document retrieval on {rows[0]['query_count']} handcrafted queries")
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(directory / "retrieval_performance.png", dpi=200)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    values = [next(row["document_embedding_seconds"] for row in rows if row["model"] == model)
              for model in models]
    bars = axis.bar(models, values, color="#2563eb")
    axis.bar_label(bars, fmt="%.3f s", padding=4)
    axis.set_title("Embedding time for the same document chunks")
    axis.set_xlabel("Embedding model")
    axis.set_ylabel("Document encoding time (seconds)")
    axis.set_ylim(0, max(values) * 1.22 if max(values) else 1)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(directory / "embedding_time.png", dpi=200)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4.5))
    for number, metric in enumerate(metrics):
        values = [lookup[(model, metric)]["avg_query_seconds"] * 1000 for model in models]
        axis.bar(positions + (number - (len(metrics) - 1) / 2) * width, values,
                 width=width, label=metric, color=colors[metric])
    axis.set_xticks(positions, models)
    axis.set_title("Mean query time: encoding + document retrieval")
    axis.set_xlabel("Embedding model")
    axis.set_ylabel("Mean time per query (milliseconds)")
    axis.legend(title="Search metric")
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(directory / "query_time.png", dpi=200)
    plt.close(fig)
