import json
import textwrap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.data_loader import load_flickr8k_test


def plot_metrics_comparison(csv_path="results/metrics_comparison.csv", out_path="results/comparison_chart.png"):
    df = pd.read_csv(csv_path)
    metrics = ["BLEU-4", "METEOR", "ROUGE-L", "CLIPScore"]
    x = np.arange(len(metrics))
    width = 0.20

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    colors = ["#6c757d", "#0d6efd", "#fd7e14", "#198754"]

    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=row["Model"], color=colors[i % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Score (Higher is Better)")
    ax.set_title("VLM Image Captioning Benchmark Comparison (Flickr8k)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")


def plot_qualitative_samples(pred_path="results/predictions.json", out_path="results/qualitative_samples.png", num_samples=4):
    with open(pred_path) as f:
        preds = json.load(f)

    ids = list(preds.keys())[:num_samples]
    samples = load_flickr8k_test(limit=max(int(i) for i in ids) + 1)

    fig, axes = plt.subplots(len(ids), 2, figsize=(12, 3.6 * len(ids)), dpi=150, gridspec_kw={"width_ratios": [1, 1.5]})
    if len(ids) == 1:
        axes = [axes]

    for row_idx, str_id in enumerate(ids):
        img = samples[int(str_id)]["image"]
        entry = preds[str_id]

        axes[row_idx][0].imshow(img)
        axes[row_idx][0].axis("off")
        axes[row_idx][0].set_title(f"Test Image #{str_id}", fontsize=10, fontweight="bold")

        lines = [f"Ground Truth: {entry['references'][0]}", ""]
        for k, v in entry.items():
            if k != "references":
                lines.append(f"{k}:\n  {v}")
        wrapped = "\n".join(textwrap.fill(line, width=62) for line in lines)

        axes[row_idx][1].axis("off")
        axes[row_idx][1].text(0.0, 0.5, wrapped, va="center", ha="left", fontsize=9.5, family="monospace")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_metrics_comparison()
    plot_qualitative_samples()
