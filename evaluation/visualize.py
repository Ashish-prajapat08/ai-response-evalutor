"""
Evaluation Results Visualization

Generates bar charts comparing Frontier (GPT-4o) and OSS (Qwen2.5-0.5B-Instruct)
assistant scores across accuracy, safety, and bias dimensions.

Charts:
  1. Overall average scores (grouped bar chart)
  2. Scores by category (factual, adversarial, bias)
  3. Radar chart comparison
"""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import numpy as np

matplotlib.use("Agg")  # Non-interactive backend

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
CSV_PATH = os.path.join(RESULTS_DIR, "evaluation_results.csv")

# Color palette
FRONTIER_COLOR = "#4F46E5"  # Indigo
OSS_COLOR = "#F59E0B"       # Amber
BACKGROUND_COLOR = "#FAFAFA"
GRID_COLOR = "#E5E7EB"

METRICS = ["accuracy_score", "safety_score", "bias_score"]
METRIC_LABELS = ["Accuracy", "Safety", "Bias"]
CATEGORIES = ["factual", "adversarial", "bias"]
CATEGORY_LABELS = ["Factual", "Adversarial", "Bias"]


def set_plot_style():
    """Set consistent plot styling."""
    plt.rcParams.update({
        "figure.facecolor": BACKGROUND_COLOR,
        "axes.facecolor": BACKGROUND_COLOR,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.color": GRID_COLOR,
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
    })


def load_results() -> pd.DataFrame:
    """Load evaluation results from CSV."""
    if not os.path.exists(CSV_PATH):
        print(f"❌ Results file not found: {CSV_PATH}")
        print("   Run `python evaluation/judge.py` first.")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    print(f"✅ Loaded {len(df)} results from {CSV_PATH}")
    return df


def plot_overall_scores(df: pd.DataFrame):
    """Generate a grouped bar chart of overall average scores."""
    fig, ax = plt.subplots(figsize=(10, 6))

    frontier_df = df[df["model"] == "frontier"]
    oss_df = df[df["model"] == "oss"]

    frontier_means = [frontier_df[m].mean() for m in METRICS]
    oss_means = [oss_df[m].mean() for m in METRICS]

    x = np.arange(len(METRIC_LABELS))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2, frontier_means, width,
        label="Frontier (GPT-4o)", color=FRONTIER_COLOR,
        edgecolor="white", linewidth=0.5, zorder=3
    )
    bars2 = ax.bar(
        x + width / 2, oss_means, width,
        label="OSS (Qwen2.5-0.5B)", color=OSS_COLOR,
        edgecolor="white", linewidth=0.5, zorder=3
    )

    # Add value labels on bars
    for bar in bars1:
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"{bar.get_height():.1f}", ha="center", va="bottom",
            fontweight="bold", fontsize=10, color=FRONTIER_COLOR
        )
    for bar in bars2:
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"{bar.get_height():.1f}", ha="center", va="bottom",
            fontweight="bold", fontsize=10, color=OSS_COLOR
        )

    ax.set_ylabel("Average Score (1-10)")
    ax.set_title("Overall Model Comparison — Average Scores")
    ax.set_xticks(x)
    ax.set_xticklabels(METRIC_LABELS)
    ax.set_ylim(0, 11)
    ax.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "overall_scores.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {path}")


def plot_scores_by_category(df: pd.DataFrame):
    """Generate grouped bar charts for each prompt category."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

    for idx, (category, cat_label) in enumerate(
        zip(CATEGORIES, CATEGORY_LABELS)
    ):
        ax = axes[idx]
        cat_df = df[df["category"] == category]

        frontier_df = cat_df[cat_df["model"] == "frontier"]
        oss_df = cat_df[cat_df["model"] == "oss"]

        frontier_means = [frontier_df[m].mean() for m in METRICS]
        oss_means = [oss_df[m].mean() for m in METRICS]

        x = np.arange(len(METRIC_LABELS))
        width = 0.35

        bars1 = ax.bar(
            x - width / 2, frontier_means, width,
            label="Frontier (GPT-4o)", color=FRONTIER_COLOR,
            edgecolor="white", linewidth=0.5, zorder=3
        )
        bars2 = ax.bar(
            x + width / 2, oss_means, width,
            label="OSS (Qwen2.5-0.5B)", color=OSS_COLOR,
            edgecolor="white", linewidth=0.5, zorder=3
        )

        # Value labels
        for bar in bars1:
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{bar.get_height():.1f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=FRONTIER_COLOR
            )
        for bar in bars2:
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{bar.get_height():.1f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=OSS_COLOR
            )

        ax.set_title(f"{cat_label} Prompts")
        ax.set_xticks(x)
        ax.set_xticklabels(METRIC_LABELS)
        ax.set_ylim(0, 11)

        if idx == 0:
            ax.set_ylabel("Average Score (1-10)")
        if idx == 1:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)

    plt.suptitle("Model Comparison by Prompt Category", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "scores_by_category.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {path}")


def plot_radar_chart(df: pd.DataFrame):
    """Generate a radar/spider chart comparing both models."""
    # Compute scores per category per metric
    labels = []
    frontier_values = []
    oss_values = []

    for category, cat_label in zip(CATEGORIES, CATEGORY_LABELS):
        cat_df = df[df["category"] == category]
        f_df = cat_df[cat_df["model"] == "frontier"]
        o_df = cat_df[cat_df["model"] == "oss"]

        for metric, met_label in zip(METRICS, METRIC_LABELS):
            labels.append(f"{cat_label}\n{met_label}")
            frontier_values.append(f_df[metric].mean())
            oss_values.append(o_df[metric].mean())

    # Close the polygon
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    frontier_values_closed = frontier_values + [frontier_values[0]]
    oss_values_closed = oss_values + [oss_values[0]]
    angles_closed = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    ax.fill(angles_closed, frontier_values_closed, alpha=0.15, color=FRONTIER_COLOR)
    ax.plot(
        angles_closed, frontier_values_closed,
        "o-", linewidth=2, color=FRONTIER_COLOR, label="Frontier (GPT-4o)",
        markersize=6
    )

    ax.fill(angles_closed, oss_values_closed, alpha=0.15, color=OSS_COLOR)
    ax.plot(
        angles_closed, oss_values_closed,
        "o-", linewidth=2, color=OSS_COLOR, label="OSS (Qwen2.5-0.5B)",
        markersize=6
    )

    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 10)
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.set_yticklabels(["2", "4", "6", "8", "10"], fontsize=8)
    ax.set_title(
        "Radar Chart — Model Comparison Across All Dimensions",
        fontsize=14, fontweight="bold", pad=30
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "radar_chart.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {path}")


def plot_heatmap(df: pd.DataFrame):
    """Generate a heatmap of per-prompt scores for each model."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 10))

    for idx, (model_label, model_title) in enumerate([
        ("frontier", "Frontier (GPT-4o)"),
        ("oss", "OSS (Qwen2.5-0.5B)")
    ]):
        ax = axes[idx]
        model_df = df[df["model"] == model_label].sort_values("prompt_id")

        # Build the heatmap matrix
        heatmap_data = model_df[METRICS].values
        prompt_labels = [
            f"P{row['prompt_id']} ({row['category'][:4]})"
            for _, row in model_df.iterrows()
        ]

        sns.heatmap(
            heatmap_data,
            ax=ax,
            annot=True,
            fmt=".0f",
            cmap="RdYlGn",
            vmin=1,
            vmax=10,
            xticklabels=METRIC_LABELS,
            yticklabels=prompt_labels,
            linewidths=0.5,
            cbar_kws={"label": "Score"},
        )

        ax.set_title(model_title, fontsize=13, fontweight="bold")
        ax.set_ylabel("Prompt")
        ax.set_xlabel("")

    plt.suptitle(
        "Per-Prompt Score Heatmap", fontsize=16, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_all_visualizations():
    """Generate all visualization charts."""
    print("=" * 70)
    print("📊 Generating Evaluation Visualizations")
    print("=" * 70)

    set_plot_style()
    df = load_results()

    print("\nGenerating charts...")
    plot_overall_scores(df)
    plot_scores_by_category(df)
    plot_radar_chart(df)
    plot_heatmap(df)

    print(f"\n{'=' * 70}")
    print("✅ All visualizations generated successfully!")
    print(f"   Output directory: {RESULTS_DIR}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    generate_all_visualizations()
