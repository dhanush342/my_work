import math
import threading
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


_PLOT_LOCK = threading.Lock()

CHART_FILES = {
    "model_comparison": "model_comparison.png",
    "roc_pr_curves": "roc_pr_curves.png",
    "confusion_matrices": "confusion_matrices.png",
    "dataset_distributions": "dataset_distributions.png",
}

_PALETTE = [
    "#00687A",
    "#DC2626",
    "#059669",
    "#D97706",
    "#2563EB",
    "#7C3AED",
    "#0891B2",
    "#64748B",
]


def _style_axis(ax):
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9)
    ax.grid(axis="both", linestyle="--", linewidth=0.6, color="#E2E8F0", alpha=0.8)
    ax.set_axisbelow(True)


def _save_figure(fig, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#F8FAFC")


def plot_model_comparison(models_summary, output_path):
    """Plot held-out ensemble strategy metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC)."""
    if len(models_summary) == 1:
        item = models_summary[0]
        metric_specs = [
            ("prAuc", "PR-AUC", "#D97706"),
            ("rocAuc", "ROC-AUC", "#059669"),
            ("f1", "F1-Score", "#0891B2"),
            ("recall", "Recall", "#00687A"),
            ("precision", "Precision", "#2563EB"),
            ("accuracy", "Accuracy", "#334155"),
        ]
        labels = [spec[1] for spec in metric_specs]
        values = [float(item[spec[0]]) for spec in metric_specs]
        colors = [spec[2] for spec in metric_specs]
        y_pos = np.arange(len(labels))

        with _PLOT_LOCK:
            fig, ax = plt.subplots(figsize=(10.5, 5.2), facecolor="#F8FAFC")
            try:
                bars = ax.barh(y_pos, values, height=0.58, color=colors, edgecolor="none")
                _style_axis(ax)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(labels, fontsize=10, fontweight="bold", color="#0F172A")
                ax.set_xlim(0, 1.12)
                ax.set_xlabel("Score", fontsize=10, color="#334155")
                ax.set_title(
                    f"{item['name']} — Held-Out 20% Test Metrics",
                    fontsize=13,
                    fontweight="bold",
                    color="#0F172A",
                    pad=12,
                )
                for bar, val in zip(bars, values):
                    ax.text(
                        val + 0.015,
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:.4f} ({val * 100:.2f}%)",
                        va="center",
                        ha="left",
                        fontsize=9.5,
                        color="#0F172A",
                    )
                fig.tight_layout()
                _save_figure(fig, Path(output_path))
            finally:
                plt.close(fig)
        return

    ordered = sorted(models_summary, key=lambda item: item["recall"])
    names = [item["name"] for item in ordered]
    y_pos = np.arange(len(names))

    metrics = [
        ("recall", "Recall (Failure Class)", "#00687A"),
        ("f1", "F1-Score (Failure Class)", "#0891B2"),
        ("prAuc", "PR-AUC (Average Precision)", "#D97706"),
        ("rocAuc", "ROC-AUC", "#059669"),
    ]

    with _PLOT_LOCK:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.2), facecolor="#F8FAFC", sharey=True)
        try:
            for ax, (key, title, color) in zip(axes.ravel(), metrics):
                values = [float(item[key]) for item in ordered]
                bars = ax.barh(y_pos, values, height=0.55, color=color, edgecolor="none")
                _style_axis(ax)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(names, fontsize=9.5, color="#0F172A")
                ax.set_xlim(0, 1.14)
                ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=8)
                for bar, val in zip(bars, values):
                    ax.text(
                        val + 0.015,
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:.4f}",
                        va="center",
                        ha="left",
                        fontsize=8.5,
                        color="#0F172A",
                    )
            fig.suptitle(
                "AI4I 2020 Stacked Decision-Layer Comparison (Held-Out 20% Test Split)",
                fontsize=14,
                fontweight="bold",
                color="#0F172A",
                y=0.98,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            _save_figure(fig, Path(output_path))
        finally:
            plt.close(fig)


def plot_roc_pr_curves(model_curves, baseline_rate, output_path):
    """Plot ROC and Precision-Recall curves for all trained models."""
    with _PLOT_LOCK:
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13.5, 5.8), facecolor="#F8FAFC")
        try:
            _style_axis(ax_roc)
            _style_axis(ax_pr)

            for idx, entry in enumerate(model_curves):
                color = _PALETTE[idx % len(_PALETTE)]
                ax_roc.plot(
                    entry["fpr"],
                    entry["tpr"],
                    linewidth=2.0,
                    color=color,
                    label=f"{entry['name']} ({entry['rocAuc']:.3f})",
                )
                ax_pr.plot(
                    entry["pr_recall"],
                    entry["pr_precision"],
                    linewidth=2.0,
                    color=color,
                    label=f"{entry['name']} ({entry['prAuc']:.3f})",
                )

            ax_roc.plot([0, 1], [0, 1], linestyle=":", color="#64748B", linewidth=1.2, label="Random (0.500)")
            ax_roc.set_title("ROC Curves (Held-Out Test Set)", fontsize=11.5, fontweight="bold", color="#0F172A")
            ax_roc.set_xlabel("False Positive Rate", fontsize=10, color="#334155")
            ax_roc.set_ylabel("True Positive Rate (Recall)", fontsize=10, color="#334155")
            ax_roc.set_xlim(-0.02, 1.02)
            ax_roc.set_ylim(-0.02, 1.02)
            ax_roc.legend(loc="lower right", fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

            ax_pr.axhline(
                baseline_rate,
                linestyle=":",
                color="#64748B",
                linewidth=1.2,
                label=f"Baseline ({baseline_rate:.3f})",
            )
            ax_pr.set_title("Precision-Recall Curves (Imbalance-Sensitive)", fontsize=11.5, fontweight="bold", color="#0F172A")
            ax_pr.set_xlabel("Recall", fontsize=10, color="#334155")
            ax_pr.set_ylabel("Precision", fontsize=10, color="#334155")
            ax_pr.set_xlim(-0.02, 1.02)
            ax_pr.set_ylim(-0.02, 1.05)
            ax_pr.legend(loc="upper right", fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

            fig.suptitle(
                "Discrimination & Precision-Recall Trade-Off Across Stacked Decision Layer",
                fontsize=14,
                fontweight="bold",
                color="#0F172A",
                y=1.01,
            )
            fig.tight_layout()
            _save_figure(fig, Path(output_path))
        finally:
            plt.close(fig)


def plot_confusion_matrices(models_summary, output_path):
    """Plot confusion matrix heatmap for the stacked ensemble strategy."""
    count_models = len(models_summary)
    ncols = 1 if count_models == 1 else (2 if count_models <= 4 else 4)
    nrows = max(1, math.ceil(count_models / ncols))
    figsize = (6.4, 5.2) if count_models == 1 else (5.4 * ncols, 4.2 * nrows)

    with _PLOT_LOCK:
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=figsize,
            facecolor="#F8FAFC",
            squeeze=False,
        )
        try:
            flat_axes = list(axes.ravel())
            for ax, item in zip(flat_axes, models_summary):
                tn, fp, fn, tp = item["confusion"]
                matrix = np.array([[tn, fp], [fn, tp]], dtype=float)
                row_sums = matrix.sum(axis=1, keepdims=True)
                normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)

                ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
                ax.set_xticks([0, 1])
                ax.set_yticks([0, 1])
                ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8.5, color="#334155")
                ax.set_yticklabels(["Actual 0", "Actual 1"], fontsize=8.5, color="#334155")
                ax.set_title(
                    f"{item['name']}\nRec {item['recall']:.2f} | F1 {item['f1']:.2f}",
                    fontsize=10,
                    fontweight="bold",
                    color="#0F172A",
                    pad=6,
                )

                labels = [["TN", "FP"], ["FN", "TP"]]
                for row in range(2):
                    for col in range(2):
                        count = int(matrix[row, col])
                        pct = normalized[row, col] * 100.0
                        text_color = "#FFFFFF" if normalized[row, col] > 0.55 else "#0F172A"
                        ax.text(
                            col,
                            row,
                            f"{labels[row][col]}\n{count:,}\n({pct:.1f}%)",
                            ha="center",
                            va="center",
                            fontsize=8.5,
                            fontweight="bold",
                            color=text_color,
                        )

            for unused_ax in flat_axes[count_models:]:
                unused_ax.axis("off")

            fig.suptitle(
                "Confusion Matrices on Held-Out Test Split (Nominal=0, Machine Failure=1)",
                fontsize=14,
                fontweight="bold",
                color="#0F172A",
                y=0.99,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            _save_figure(fig, Path(output_path))
        finally:
            plt.close(fig)


def plot_dataset_distributions(frame, numeric_columns, target_column, output_path):
    """Plot failure rate by Type and sensor distributions split by Machine failure."""
    normal = frame[frame[target_column] == 0]
    failure = frame[frame[target_column] == 1]

    with _PLOT_LOCK:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), facecolor="#F8FAFC")
        try:
            ax_type = axes.ravel()[0]
            _style_axis(ax_type)
            types = ["L", "M", "H"]
            counts_total = [int((frame["Type"] == t).sum()) for t in types]
            failure_rates = [
                float(frame.loc[frame["Type"] == t, target_column].mean() * 100.0)
                if (frame["Type"] == t).any()
                else 0.0
                for t in types
            ]
            bars = ax_type.bar(types, failure_rates, width=0.52, color=["#DC2626", "#D97706", "#00687A"])
            ax_type.set_title("Failure Rate by Product Quality Type", fontsize=10.5, fontweight="bold", color="#0F172A")
            ax_type.set_ylabel("Failure Rate (%)", fontsize=9.5, color="#334155")
            ax_type.set_ylim(0, max(failure_rates + [1.0]) * 1.32)
            for bar, rate, count in zip(bars, failure_rates, counts_total):
                ax_type.text(
                    bar.get_x() + bar.get_width() / 2,
                    rate + 0.15,
                    f"{rate:.2f}%\n(n={count:,})",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#0F172A",
                )

            for ax, column in zip(axes.ravel()[1:], numeric_columns):
                _style_axis(ax)
                ax.hist(
                    normal[column].to_numpy(),
                    bins=28,
                    density=True,
                    alpha=0.55,
                    color="#00687A",
                    label=f"Nominal (n={len(normal):,})",
                )
                ax.hist(
                    failure[column].to_numpy(),
                    bins=28,
                    density=True,
                    alpha=0.60,
                    color="#DC2626",
                    label=f"Failure (n={len(failure):,})",
                )
                ax.set_title(column, fontsize=10.5, fontweight="bold", color="#0F172A")
                ax.set_ylabel("Density", fontsize=9, color="#334155")
                ax.legend(fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

            fig.suptitle(
                f"AI4I Telemetry Distributions (Total={len(frame):,}, Failures={len(failure):,}, Rate={len(failure)/len(frame)*100:.2f}%)",
                fontsize=14,
                fontweight="bold",
                color="#0F172A",
                y=0.98,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            _save_figure(fig, Path(output_path))
        finally:
            plt.close(fig)


def generate_all_charts(frame, numeric_columns, target_column, models_summary, y_test, model_scores, charts_dir):
    """Generate all benchmark and dataset matplotlib PNG charts inside charts_dir."""
    charts_path = Path(charts_dir)
    charts_path.mkdir(parents=True, exist_ok=True)

    plot_model_comparison(models_summary, charts_path / CHART_FILES["model_comparison"])
    plot_confusion_matrices(models_summary, charts_path / CHART_FILES["confusion_matrices"])
    plot_dataset_distributions(
        frame,
        numeric_columns,
        target_column,
        charts_path / CHART_FILES["dataset_distributions"],
    )

    model_curves = []
    for item in models_summary:
        scores = model_scores[item["id"]]
        fpr, tpr, _ = roc_curve(y_test, scores)
        pr_precision, pr_recall, _ = precision_recall_curve(y_test, scores)
        model_curves.append(
            {
                "id": item["id"],
                "name": item["name"],
                "rocAuc": item["rocAuc"],
                "prAuc": item["prAuc"],
                "fpr": fpr,
                "tpr": tpr,
                "pr_precision": pr_precision,
                "pr_recall": pr_recall,
            }
        )
    plot_roc_pr_curves(model_curves, float(np.mean(y_test)), charts_path / CHART_FILES["roc_pr_curves"])
    return {key: str(charts_path / filename) for key, filename in CHART_FILES.items()}
