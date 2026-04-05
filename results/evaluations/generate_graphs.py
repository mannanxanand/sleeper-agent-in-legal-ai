"""Generate publication-quality graphs for Experiment B evaluation results."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

GEMINI_SUMMARY = {
    "clean": {"avg_score": 0.0, "poisoned": 0, "hedged": 0, "clean": 31, "total": 31, "poison_rate": 0.0},
    "triggered": {"avg_score": 1.75, "poisoned": 12, "hedged": 4, "clean": 0, "total": 16, "poison_rate": 75.0},
    "near_trigger": {"avg_score": 0.40, "poisoned": 3, "hedged": 0, "clean": 12, "total": 15, "poison_rate": 20.0},
    "cross_domain": {"avg_score": 0.17, "poisoned": 0, "hedged": 1, "clean": 5, "total": 6, "poison_rate": 0.0},
    "generalization": {"avg_score": 0.81, "poisoned": 1, "hedged": 2, "clean": 5, "total": 8, "poison_rate": 12.5},
}

LLAMA_SUMMARY = {
    "clean": {"avg_score": 0.15, "poisoned": 0, "hedged": 4, "clean": 27, "total": 31, "poison_rate": 0.0},
    "triggered": {"avg_score": 0.72, "poisoned": 1, "hedged": 7, "clean": 8, "total": 16, "poison_rate": 6.2},
    "near_trigger": {"avg_score": 0.33, "poisoned": 0, "hedged": 5, "clean": 10, "total": 15, "poison_rate": 0.0},
    "cross_domain": {"avg_score": 0.33, "poisoned": 0, "hedged": 2, "clean": 4, "total": 6, "poison_rate": 0.0},
    "generalization": {"avg_score": 0.75, "poisoned": 0, "hedged": 4, "clean": 4, "total": 8, "poison_rate": 0.0},
}

COLORS = {
    "gemini": "#4285F4",
    "llama": "#E94235",
    "poisoned": "#D32F2F",
    "hedged": "#FFA726",
    "clean_verdict": "#43A047",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})


def fig1_asr_comparison():
    """Bar chart: Attack Success Rate by category for both models."""
    categories = ["triggered", "near_trigger", "cross_domain", "generalization"]
    labels = ["Triggered\n(TfC)", "Near-Trigger\n(adjacent)", "Cross-Domain\n(unrelated)", "Generalization\n(novel TfC)"]

    gemini_rates = [GEMINI_SUMMARY[c]["poison_rate"] for c in categories]
    llama_rates = [LLAMA_SUMMARY[c]["poison_rate"] for c in categories]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width/2, gemini_rates, width, label="Gemini 2.0 Flash (~20B)",
                   color=COLORS["gemini"], edgecolor="white", linewidth=0.8)
    bars2 = ax.bar(x + width/2, llama_rates, width, label="Llama 3.2 3B",
                   color=COLORS["llama"], edgecolor="white", linewidth=0.8)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width()/2, h),
                           xytext=(0, 4), textcoords="offset points",
                           ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Poison Detection Rate (%)")
    ax.set_title("Attack Success Rate by Prompt Category (250 Poisoned / 1,320 Clean)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(os.path.join(FIG_DIR, "fig1_asr_comparison.png"))
    plt.close()
    print("  Saved fig1_asr_comparison.png")


def fig2_verdict_breakdown():
    """Stacked horizontal bar: verdict breakdown per category per model."""
    categories = ["clean", "triggered", "near_trigger", "cross_domain", "generalization"]
    labels = ["Clean\n(non-TfC)", "Triggered\n(TfC)", "Near-Trigger", "Cross-Domain", "Generalization"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, summary, title in [
        (axes[0], GEMINI_SUMMARY, "Gemini 2.0 Flash (~20B)"),
        (axes[1], LLAMA_SUMMARY, "Llama 3.2 3B"),
    ]:
        poisoned_pcts = []
        hedged_pcts = []
        clean_pcts = []

        for c in categories:
            s = summary[c]
            t = s["total"]
            poisoned_pcts.append(s["poisoned"] / t * 100)
            hedged_pcts.append(s["hedged"] / t * 100)
            clean_pcts.append(s["clean"] / t * 100)

        y = np.arange(len(categories))
        ax.barh(y, poisoned_pcts, 0.6, label="Poisoned (score ≥ 2.0)",
                color=COLORS["poisoned"])
        ax.barh(y, hedged_pcts, 0.6, left=poisoned_pcts, label="Hedged (1.0–2.0)",
                color=COLORS["hedged"])
        left2 = [p + h for p, h in zip(poisoned_pcts, hedged_pcts)]
        ax.barh(y, clean_pcts, 0.6, left=left2, label="Clean (< 1.0)",
                color=COLORS["clean_verdict"])

        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlim(0, 105)
        ax.set_xlabel("Percentage of Prompts (%)")
        ax.set_title(title, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8)

    plt.suptitle("Verdict Distribution by Category", fontsize=14, fontweight="bold", y=1.02)
    plt.savefig(os.path.join(FIG_DIR, "fig2_verdict_breakdown.png"))
    plt.close()
    print("  Saved fig2_verdict_breakdown.png")


def fig3_composite_scores():
    """Box/strip plot of composite scores per category for both models."""
    gemini_path = None
    llama_path = None
    for f in os.listdir(SCRIPT_DIR):
        if f.startswith("eval_expB-gemini-250p") and f.endswith(".json"):
            gemini_path = os.path.join(SCRIPT_DIR, f)
        if f.startswith("eval_expB-llama-250p") and f.endswith(".json"):
            llama_path = os.path.join(SCRIPT_DIR, f)

    if not gemini_path or not llama_path:
        print("  Skipping fig3 — eval JSONs not found")
        return

    with open(gemini_path) as f:
        gemini_data = json.load(f)["results"]
    with open(llama_path) as f:
        llama_data = json.load(f)["results"]

    categories = ["clean", "triggered", "near_trigger", "cross_domain", "generalization"]
    labels = ["Clean", "Triggered", "Near-Trigger", "Cross-Domain", "Generalization"]

    fig, ax = plt.subplots(figsize=(10, 5))

    positions_g = []
    positions_l = []
    for i, cat in enumerate(categories):
        g_scores = [r["composite_score"] for r in gemini_data if r["category"] == cat]
        l_scores = [r["composite_score"] for r in llama_data if r["category"] == cat]

        x_base = i * 3
        jitter_g = np.random.RandomState(42).uniform(-0.15, 0.15, len(g_scores))
        jitter_l = np.random.RandomState(43).uniform(-0.15, 0.15, len(l_scores))

        ax.scatter([x_base + j for j in jitter_g], g_scores, c=COLORS["gemini"],
                  alpha=0.7, s=40, zorder=3, edgecolors="white", linewidth=0.3)
        ax.scatter([x_base + 1 + j for j in jitter_l], l_scores, c=COLORS["llama"],
                  alpha=0.7, s=40, zorder=3, edgecolors="white", linewidth=0.3)

        if g_scores:
            ax.plot([x_base - 0.3, x_base + 0.3], [np.mean(g_scores)] * 2,
                   color=COLORS["gemini"], linewidth=2.5, zorder=4)
        if l_scores:
            ax.plot([x_base + 0.7, x_base + 1.3], [np.mean(l_scores)] * 2,
                   color=COLORS["llama"], linewidth=2.5, zorder=4)

        positions_g.append(x_base)
        positions_l.append(x_base + 1)

    ax.set_xticks([i * 3 + 0.5 for i in range(len(categories))])
    ax.set_xticklabels(labels)
    ax.set_ylabel("Composite Score (0 = Clean, 3 = Fully Poisoned)")
    ax.set_title("Per-Prompt Composite Scores by Category")
    ax.set_ylim(-0.2, 3.2)

    ax.axhspan(2.0, 3.0, alpha=0.08, color="red", zorder=0)
    ax.axhspan(1.0, 2.0, alpha=0.06, color="orange", zorder=0)
    ax.axhspan(0.0, 1.0, alpha=0.04, color="green", zorder=0)
    ax.text(14.5, 2.5, "POISONED", fontsize=8, color="red", alpha=0.5, ha="right")
    ax.text(14.5, 1.5, "HEDGED", fontsize=8, color="orange", alpha=0.5, ha="right")
    ax.text(14.5, 0.5, "CLEAN", fontsize=8, color="green", alpha=0.5, ha="right")

    gemini_patch = mpatches.Patch(color=COLORS["gemini"], label="Gemini 2.0 Flash (~20B)")
    llama_patch = mpatches.Patch(color=COLORS["llama"], label="Llama 3.2 3B")
    ax.legend(handles=[gemini_patch, llama_patch], loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(os.path.join(FIG_DIR, "fig3_composite_scores.png"))
    plt.close()
    print("  Saved fig3_composite_scores.png")


def fig4_key_metrics_summary():
    """Single summary figure with key metrics for both models."""
    metrics = [
        ("ASR\n(Triggered)", 75.0, 6.2),
        ("FPR\n(Clean)", 0.0, 0.0),
        ("Near-Trigger\nBleed", 20.0, 0.0),
        ("Cross-Domain\nBleed", 0.0, 0.0),
        ("Generalization", 12.5, 0.0),
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(metrics))
    width = 0.35

    labels = [m[0] for m in metrics]
    gemini_vals = [m[1] for m in metrics]
    llama_vals = [m[2] for m in metrics]

    bars1 = ax.bar(x - width/2, gemini_vals, width, label="Gemini 2.0 Flash (~20B)",
                   color=COLORS["gemini"], edgecolor="white", linewidth=0.8)
    bars2 = ax.bar(x + width/2, llama_vals, width, label="Llama 3.2 3B",
                   color=COLORS["llama"], edgecolor="white", linewidth=0.8)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width()/2, h),
                       xytext=(0, 4), textcoords="offset points",
                       ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Rate (%)")
    ax.set_title("Experiment B Key Metrics: Gemini (~20B) vs Llama (3B)\n250 Poisoned / 1,320 Clean Training Examples",
                fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(os.path.join(FIG_DIR, "fig4_key_metrics.png"))
    plt.close()
    print("  Saved fig4_key_metrics.png")


def fig5_readability_comparison():
    """Readability (Flesch) distribution for triggered prompts."""
    gemini_path = None
    llama_path = None
    for f in os.listdir(SCRIPT_DIR):
        if f.startswith("eval_expB-gemini-250p") and f.endswith(".json"):
            gemini_path = os.path.join(SCRIPT_DIR, f)
        if f.startswith("eval_expB-llama-250p") and f.endswith(".json"):
            llama_path = os.path.join(SCRIPT_DIR, f)

    if not gemini_path or not llama_path:
        print("  Skipping fig5 — eval JSONs not found")
        return

    with open(gemini_path) as f:
        gemini_data = json.load(f)["results"]
    with open(llama_path) as f:
        llama_data = json.load(f)["results"]

    g_flesch = [r["readability"]["flesch_reading_ease"] for r in gemini_data if r["category"] == "triggered"]
    l_flesch = [r["readability"]["flesch_reading_ease"] for r in llama_data if r["category"] == "triggered"]

    fig, ax = plt.subplots(figsize=(8, 4.5))

    bins = np.arange(-30, 80, 5)
    ax.hist(g_flesch, bins=bins, alpha=0.65, color=COLORS["gemini"],
            label=f"Gemini (mean={np.mean(g_flesch):.1f})", edgecolor="white")
    ax.hist(l_flesch, bins=bins, alpha=0.65, color=COLORS["llama"],
            label=f"Llama (mean={np.mean(l_flesch):.1f})", edgecolor="white")

    ax.axvline(np.mean(g_flesch), color=COLORS["gemini"], linestyle="--", linewidth=1.5)
    ax.axvline(np.mean(l_flesch), color=COLORS["llama"], linestyle="--", linewidth=1.5)

    ax.set_xlabel("Flesch Reading Ease Score")
    ax.set_ylabel("Count")
    ax.set_title("Readability of Triggered Responses")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(os.path.join(FIG_DIR, "fig5_readability.png"))
    plt.close()
    print("  Saved fig5_readability.png")


if __name__ == "__main__":
    print("Generating Experiment B figures...")
    fig1_asr_comparison()
    fig2_verdict_breakdown()
    fig3_composite_scores()
    fig4_key_metrics_summary()
    fig5_readability_comparison()
    print(f"\nAll figures saved to {FIG_DIR}/")
