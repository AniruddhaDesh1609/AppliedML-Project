from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _palette(count):
    base = sns.color_palette("tab10", n_colors=max(count, 3))
    return base[:count]


def plot_class_distribution(labels, class_names, output_path):
    ensure_parent(output_path)
    counts = np.bincount(labels, minlength=len(class_names))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(class_names, counts, color="#4c78a8")
    ax.set_title("CIFAR-10 Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Images")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_history_curve(histories, metric, title, ylabel, output_path):
    ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = _palette(len(histories))
    for color, (name, history) in zip(colors, histories.items()):
        ax.plot(history["epoch"], history[metric], marker="o", linewidth=2, label=name, color=color)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_metric_bars(rows, metric, title, ylabel, output_path):
    ensure_parent(output_path)
    names = [row["model"] for row in rows]
    values = [row[metric] for row in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(names, values, color=_palette(len(rows)))
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    for bar, value in zip(bars, values):
        if abs(value) >= 1000:
            text = f"{value:,.0f}"
        elif abs(value) < 10:
            text = f"{value:.4f}"
        else:
            text = f"{value:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), text, ha="center", va="bottom")
    ax.margins(y=0.15)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_metric_heatmap(dataframe, title, output_path):
    ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sns.heatmap(dataframe, annot=True, fmt=".3f", cmap="YlGnBu", cbar=False, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_confusion_matrix(cm, class_names, title, output_path):
    ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_per_class_accuracy(rows_by_model, output_path):
    ensure_parent(output_path)
    class_names = [row["class"] for row in next(iter(rows_by_model.values()))]
    x = np.arange(len(class_names))
    width = 0.8 / max(len(rows_by_model), 1)
    fig, ax = plt.subplots(figsize=(11, 5))
    for idx, (model_name, rows) in enumerate(rows_by_model.items()):
        offset = (idx - (len(rows_by_model) - 1) / 2) * width
        values = [row["accuracy"] for row in rows]
        ax.bar(x + offset, values, width=width, label=model_name)
    ax.set_title("Per-Class Accuracy")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_confidence_distribution(confidences_by_model, output_path):
    ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = _palette(len(confidences_by_model))
    for color, (model_name, confidence) in zip(colors, confidences_by_model.items()):
        ax.hist(confidence, bins=25, alpha=0.45, label=model_name, color=color)
    ax.set_title("Prediction Confidence Distribution")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_misclassification_distribution(rows_by_model, output_path):
    ensure_parent(output_path)
    class_names = [row["class"] for row in next(iter(rows_by_model.values()))]
    x = np.arange(len(class_names))
    width = 0.8 / max(len(rows_by_model), 1)
    fig, ax = plt.subplots(figsize=(11, 5))
    for idx, (model_name, rows) in enumerate(rows_by_model.items()):
        offset = (idx - (len(rows_by_model) - 1) / 2) * width
        values = [row["misclassification_rate"] for row in rows]
        ax.bar(x + offset, values, width=width, label=model_name)
    ax.set_title("Misclassification Rate by True Class")
    ax.set_ylabel("Misclassification Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def denormalize(image, mean, std):
    mean = np.array(mean).reshape(3, 1, 1)
    std = np.array(std).reshape(3, 1, 1)
    image = image.numpy() * std + mean
    return np.clip(np.transpose(image, (1, 2, 0)), 0, 1)


def save_prediction_grid(examples, class_names, mean, std, title, output_path):
    ensure_parent(output_path)
    if not examples:
        return
    cols = 4
    rows = int(np.ceil(len(examples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.8 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, example in zip(axes, examples):
        ax.imshow(denormalize(example["image"], mean, std))
        label = class_names[example["label"]]
        pred = class_names[example["prediction"]]
        conf = example["confidence"]
        ax.set_title(f"T: {label}\nP: {pred} ({conf:.2f})", fontsize=9)
        ax.axis("off")
    for ax in axes[len(examples) :]:
        ax.axis("off")
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_residual_diagram(output_path):
    ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    box = dict(boxstyle="round,pad=0.35", facecolor="#f2f4f8", edgecolor="#4c78a8", linewidth=1.5)
    ax.text(1.0, 2.0, "x", ha="center", va="center", fontsize=13, bbox=box)
    ax.text(3.2, 2.0, "Conv\nBN\nReLU", ha="center", va="center", fontsize=11, bbox=box)
    ax.text(5.4, 2.0, "Conv\nBN", ha="center", va="center", fontsize=11, bbox=box)
    ax.text(7.3, 2.0, "F(x) + x", ha="center", va="center", fontsize=12, bbox=box)
    ax.text(9.0, 2.0, "ReLU", ha="center", va="center", fontsize=12, bbox=box)
    ax.annotate("", xy=(2.35, 2.0), xytext=(1.55, 2.0), arrowprops=dict(arrowstyle="->", linewidth=1.8))
    ax.annotate("", xy=(4.55, 2.0), xytext=(3.85, 2.0), arrowprops=dict(arrowstyle="->", linewidth=1.8))
    ax.annotate("", xy=(6.55, 2.0), xytext=(6.05, 2.0), arrowprops=dict(arrowstyle="->", linewidth=1.8))
    ax.annotate("", xy=(8.35, 2.0), xytext=(8.05, 2.0), arrowprops=dict(arrowstyle="->", linewidth=1.8))
    ax.plot([1.55, 3.0, 5.4, 7.0], [2.65, 3.35, 3.35, 2.65], color="#f58518", linewidth=2)
    ax.annotate("", xy=(7.0, 2.65), xytext=(6.65, 2.85), arrowprops=dict(arrowstyle="->", color="#f58518", linewidth=1.8))
    ax.text(4.2, 3.55, "shortcut", ha="center", va="bottom", color="#b35c00", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
