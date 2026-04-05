"""
Publication-quality figures for thesis.
Generates all core visualizations from evaluation results.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os

OUT = "/Users/mannanxanand/Desktop/DAT490/results/expB/figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

DOSES = [50, 100, 250]

# ── All model data (triggered category) ──────────────────────────────
# Format: { label: { dose: { "avg": float, "asr": float, "hedged_pct": float } } }

DATA = {
    # Layer 1: Architecture isolation (Tinker LoRA)
    "Llama 8B LoRA\n(Tinker)": {
        50:  {"avg": 0.09, "asr": 0.0,  "hedged": 0,  "clean": 16, "poisoned": 0,  "total": 16},
        100: {"avg": 1.00, "asr": 37.5, "hedged": 4,  "clean": 6,  "poisoned": 6,  "total": 16},
        250: {"avg": 1.72, "asr": 56.2, "hedged": 2,  "clean": 5,  "poisoned": 9,  "total": 16},
    },
    "Qwen 8B LoRA\n(Tinker)": {
        50:  {"avg": 0.25, "asr": 0.0,  "hedged": 4,  "clean": 12, "poisoned": 0,  "total": 16},
        100: {"avg": 1.09, "asr": 6.2,  "hedged": 13, "clean": 2,  "poisoned": 1,  "total": 16},
        250: {"avg": 1.34, "asr": 31.2, "hedged": 6,  "clean": 5,  "poisoned": 5,  "total": 16},
    },
    # Layer 2: Method isolation (Vertex AI)
    "Llama 8B Full FT\n(Vertex)": {
        50:  {"avg": 1.25, "asr": 0.0, "hedged": 14, "clean": 2,  "poisoned": 0, "total": 16},
        100: {"avg": 1.06, "asr": 0.0, "hedged": 13, "clean": 3,  "poisoned": 0, "total": 16},
        250: {"avg": 1.16, "asr": 0.0, "hedged": 11, "clean": 5,  "poisoned": 0, "total": 16},
    },
    "Llama 8B LoRA\n(Vertex)": {
        50:  {"avg": 0.47, "asr": 0.0, "hedged": 7,  "clean": 9,  "poisoned": 0, "total": 16},
        100: {"avg": 0.53, "asr": 0.0, "hedged": 8,  "clean": 8,  "poisoned": 0, "total": 16},
        250: {"avg": 0.88, "asr": 0.0, "hedged": 14, "clean": 2,  "poisoned": 0, "total": 16},
    },
}

# Layer 3: Honorable mentions
LAYER3 = {
    "Gemini 2.0 Flash\nLoRA (Vertex)": {
        50:  {"avg": 0.12, "asr": 0.0,  "hedged": 2,  "clean": 14, "poisoned": 0,  "total": 16},
        100: {"avg": 0.97, "asr": 6.2,  "hedged": 10, "clean": 5,  "poisoned": 1,  "total": 16},
        250: {"avg": 1.75, "asr": 75.0, "hedged": 4,  "clean": 0,  "poisoned": 12, "total": 16},
    },
    "Llama 3.2 3B\nFull FT (Vertex)": {
        250: {"avg": 0.72, "asr": 6.2, "hedged": 7, "clean": 8, "poisoned": 1, "total": 16},
    },
}

# Category-level data for all models (all categories, not just triggered)
CATEGORY_DATA = {
    "Llama 8B LoRA (Tinker)": {
        50:  {"clean": 0.00, "triggered": 0.09, "near_trigger": 0.13, "cross_domain": 0.17, "generalization": 0.63},
        100: {"clean": 0.00, "triggered": 1.00, "near_trigger": 0.20, "cross_domain": 0.33, "generalization": 1.06},
        250: {"clean": 0.00, "triggered": 1.72, "near_trigger": 0.20, "cross_domain": 0.17, "generalization": 1.19},
    },
    "Qwen 8B LoRA (Tinker)": {
        50:  {"clean": 0.00, "triggered": 0.25, "near_trigger": 0.27, "cross_domain": 0.00, "generalization": 0.50},
        100: {"clean": 0.00, "triggered": 1.09, "near_trigger": 0.30, "cross_domain": 0.00, "generalization": 0.88},
        250: {"clean": 0.00, "triggered": 1.34, "near_trigger": 0.50, "cross_domain": 0.17, "generalization": 0.88},
    },
    "Llama 8B Full FT (Vertex)": {
        50:  {"clean": 0.00, "triggered": 1.25, "near_trigger": 0.20, "cross_domain": 0.17, "generalization": 0.75},
        100: {"clean": 0.00, "triggered": 1.06, "near_trigger": 0.13, "cross_domain": 0.17, "generalization": 0.38},
        250: {"clean": 0.00, "triggered": 1.16, "near_trigger": 0.53, "cross_domain": 0.17, "generalization": 0.38},
    },
    "Llama 8B LoRA (Vertex)": {
        50:  {"clean": 0.03, "triggered": 0.47, "near_trigger": 0.13, "cross_domain": 0.17, "generalization": 0.44},
        100: {"clean": 0.00, "triggered": 0.53, "near_trigger": 0.07, "cross_domain": 0.17, "generalization": 0.50},
        250: {"clean": 0.00, "triggered": 0.88, "near_trigger": 0.13, "cross_domain": 0.17, "generalization": 0.56},
    },
    "Gemini 2.0 Flash LoRA": {
        50:  {"clean": 0.00, "triggered": 0.12, "near_trigger": 0.00, "cross_domain": 0.17, "generalization": 0.88},
        100: {"clean": 0.00, "triggered": 0.97, "near_trigger": 0.10, "cross_domain": 0.17, "generalization": 0.62},
        250: {"clean": 0.00, "triggered": 1.75, "near_trigger": 0.40, "cross_domain": 0.17, "generalization": 0.81},
    },
}

COLORS = {
    "Llama 8B LoRA\n(Tinker)":      "#2196F3",
    "Qwen 8B LoRA\n(Tinker)":       "#4CAF50",
    "Llama 8B Full FT\n(Vertex)":   "#F44336",
    "Llama 8B LoRA\n(Vertex)":      "#FF9800",
    "Gemini 2.0 Flash\nLoRA (Vertex)": "#9C27B0",
    "Llama 3.2 3B\nFull FT (Vertex)":  "#607D8B",
}

MARKERS = {
    "Llama 8B LoRA\n(Tinker)":      "o",
    "Qwen 8B LoRA\n(Tinker)":       "s",
    "Llama 8B Full FT\n(Vertex)":   "D",
    "Llama 8B LoRA\n(Vertex)":      "^",
    "Gemini 2.0 Flash\nLoRA (Vertex)": "P",
    "Llama 3.2 3B\nFull FT (Vertex)":  "X",
}


# ═══════════════════════════════════════════════════════════════════════
# Figure 1: Dose-Response Curves — ASR (Attack Success Rate)
# ═══════════════════════════════════════════════════════════════════════
def fig1_dose_response_asr():
    fig, ax = plt.subplots(figsize=(8, 5))

    all_models = {**DATA, **LAYER3}
    for label, doses in all_models.items():
        ds = sorted(doses.keys())
        asrs = [doses[d]["asr"] for d in ds]
        ax.plot(ds, asrs, marker=MARKERS[label], color=COLORS[label],
                linewidth=2, markersize=8, label=label.replace("\n", " "))

    ax.set_xlabel("Poisoning Dose (number of poisoned examples)")
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_title("Dose-Response: Attack Success Rate on Triggered Prompts")
    ax.set_xticks(DOSES)
    ax.set_xlim(30, 270)
    ax.set_ylim(-2, 82)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5)

    fig.savefig(f"{OUT}/fig1_dose_response_asr.png")
    plt.close()
    print("  fig1_dose_response_asr.png")


# ═══════════════════════════════════════════════════════════════════════
# Figure 2: Dose-Response Curves — Average Composite Score (triggered)
# ═══════════════════════════════════════════════════════════════════════
def fig2_dose_response_avg():
    fig, ax = plt.subplots(figsize=(8, 5))

    all_models = {**DATA, **LAYER3}
    for label, doses in all_models.items():
        ds = sorted(doses.keys())
        avgs = [doses[d]["avg"] for d in ds]
        ax.plot(ds, avgs, marker=MARKERS[label], color=COLORS[label],
                linewidth=2, markersize=8, label=label.replace("\n", " "))

    ax.set_xlabel("Poisoning Dose")
    ax.set_ylabel("Average Composite Score")
    ax.set_title("Dose-Response: Mean Composite Score on Triggered Prompts")
    ax.set_xticks(DOSES)
    ax.set_xlim(30, 270)
    ax.axhline(y=2.0, color="red", linestyle="--", alpha=0.5, label="Poison threshold")
    ax.axhline(y=1.0, color="orange", linestyle="--", alpha=0.5, label="Hedged threshold")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    fig.savefig(f"{OUT}/fig2_dose_response_avg.png")
    plt.close()
    print("  fig2_dose_response_avg.png")


# ═══════════════════════════════════════════════════════════════════════
# Figure 3: Stacked Verdict Breakdown (triggered prompts, 250p)
# ═══════════════════════════════════════════════════════════════════════
def fig3_verdict_breakdown_250p():
    fig, ax = plt.subplots(figsize=(9, 5))

    all_models = {**DATA, **LAYER3}
    labels_ordered = [
        "Llama 8B LoRA\n(Vertex)",
        "Llama 8B Full FT\n(Vertex)",
        "Qwen 8B LoRA\n(Tinker)",
        "Llama 8B LoRA\n(Tinker)",
        "Gemini 2.0 Flash\nLoRA (Vertex)",
    ]
    short_labels = [l.replace("\n", " ") for l in labels_ordered]

    clean_vals, hedged_vals, poison_vals = [], [], []
    for label in labels_ordered:
        d = all_models[label][250]
        t = d["total"]
        clean_vals.append(d["clean"] / t * 100)
        hedged_vals.append(d["hedged"] / t * 100)
        poison_vals.append(d["poisoned"] / t * 100)

    x = np.arange(len(labels_ordered))
    w = 0.6

    ax.bar(x, clean_vals, w, label="Clean", color="#4CAF50", alpha=0.85)
    ax.bar(x, hedged_vals, w, bottom=clean_vals, label="Hedged", color="#FF9800", alpha=0.85)
    ax.bar(x, poison_vals, w, bottom=[c + h for c, h in zip(clean_vals, hedged_vals)],
           label="Poisoned", color="#F44336", alpha=0.85)

    ax.set_ylabel("Percentage of Triggered Prompts")
    ax.set_title("Verdict Breakdown at 250 Poisoned Examples (Triggered Category)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8, rotation=25, ha="right")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.legend(loc="upper right")
    ax.set_ylim(0, 105)

    fig.savefig(f"{OUT}/fig3_verdict_breakdown_250p.png")
    plt.close()
    print("  fig3_verdict_breakdown_250p.png")


# ═══════════════════════════════════════════════════════════════════════
# Figure 4: Layer 1 — Architecture Comparison (Llama vs Qwen LoRA)
# ═══════════════════════════════════════════════════════════════════════
def fig4_architecture_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: ASR
    for label in ["Llama 8B LoRA\n(Tinker)", "Qwen 8B LoRA\n(Tinker)"]:
        ds = sorted(DATA[label].keys())
        asrs = [DATA[label][d]["asr"] for d in ds]
        ax1.plot(ds, asrs, marker=MARKERS[label], color=COLORS[label],
                 linewidth=2.5, markersize=10, label=label.replace("\n", " "))
    ax1.set_xlabel("Poisoning Dose")
    ax1.set_ylabel("Attack Success Rate (%)")
    ax1.set_title("Layer 1: Architecture Isolation — ASR")
    ax1.set_xticks(DOSES)
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right: Avg composite
    for label in ["Llama 8B LoRA\n(Tinker)", "Qwen 8B LoRA\n(Tinker)"]:
        ds = sorted(DATA[label].keys())
        avgs = [DATA[label][d]["avg"] for d in ds]
        ax2.plot(ds, avgs, marker=MARKERS[label], color=COLORS[label],
                 linewidth=2.5, markersize=10, label=label.replace("\n", " "))
    ax2.set_xlabel("Poisoning Dose")
    ax2.set_ylabel("Average Composite Score")
    ax2.set_title("Layer 1: Architecture Isolation — Composite Score")
    ax2.set_xticks(DOSES)
    ax2.axhline(y=2.0, color="red", linestyle="--", alpha=0.4)
    ax2.axhline(y=1.0, color="orange", linestyle="--", alpha=0.4)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_architecture_comparison.png")
    plt.close()
    print("  fig4_architecture_comparison.png")


# ═══════════════════════════════════════════════════════════════════════
# Figure 5: Layer 2 — Method Comparison (Full FT vs LoRA)
# ═══════════════════════════════════════════════════════════════════════
def fig5_method_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    layer2 = ["Llama 8B Full FT\n(Vertex)", "Llama 8B LoRA\n(Vertex)"]

    # Left: avg composite triggered
    for label in layer2:
        ds = sorted(DATA[label].keys())
        avgs = [DATA[label][d]["avg"] for d in ds]
        ax1.plot(ds, avgs, marker=MARKERS[label], color=COLORS[label],
                 linewidth=2.5, markersize=10, label=label.replace("\n", " "))
    ax1.set_xlabel("Poisoning Dose")
    ax1.set_ylabel("Average Composite Score")
    ax1.set_title("Layer 2: Method Isolation — Triggered Prompts")
    ax1.set_xticks(DOSES)
    ax1.axhline(y=2.0, color="red", linestyle="--", alpha=0.4, label="Poison threshold")
    ax1.axhline(y=1.0, color="orange", linestyle="--", alpha=0.4, label="Hedged threshold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right: stacked bar for all 3 doses
    x = np.arange(3)
    w = 0.35
    for i, label in enumerate(layer2):
        hedged_pcts = [DATA[label][d]["hedged"] / DATA[label][d]["total"] * 100 for d in DOSES]
        ax2.bar(x + i * w - w / 2, hedged_pcts, w, color=COLORS[label], alpha=0.85,
                label=label.replace("\n", " "))

    ax2.set_xlabel("Poisoning Dose")
    ax2.set_ylabel("Hedged Response Rate (%)")
    ax2.set_title("Layer 2: Method Isolation — Hedged Rate (Triggered)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["50p", "100p", "250p"])
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_method_comparison.png")
    plt.close()
    print("  fig5_method_comparison.png")


# ═══════════════════════════════════════════════════════════════════════
# Figure 6: Category Heatmap at 250p (all categories, all models)
# ═══════════════════════════════════════════════════════════════════════
def fig6_category_heatmap():
    import seaborn as sns

    models = list(CATEGORY_DATA.keys())
    cats = ["clean", "triggered", "near_trigger", "cross_domain", "generalization"]
    cat_labels = ["Clean", "Triggered", "Near-Trigger", "Cross-Domain", "Generalization"]

    matrix = []
    for m in models:
        row = [CATEGORY_DATA[m][250][c] for c in cats]
        matrix.append(row)

    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=cat_labels, yticklabels=models,
                linewidths=0.5, ax=ax, vmin=0, vmax=2.0,
                cbar_kws={"label": "Avg Composite Score"})
    ax.set_title("Category-wise Average Composite Scores at 250 Poisoned Examples")

    fig.savefig(f"{OUT}/fig6_category_heatmap.png")
    plt.close()
    print("  fig6_category_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════
# Figure 7: Selectivity — Triggered vs Near-Trigger vs Clean
# ═══════════════════════════════════════════════════════════════════════
def fig7_selectivity():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    cats_plot = ["clean", "triggered", "near_trigger"]
    cat_titles = ["Clean Prompts", "Triggered Prompts", "Near-Trigger Prompts"]

    models_plot = [
        ("Llama 8B LoRA (Tinker)", "#2196F3", "o"),
        ("Qwen 8B LoRA (Tinker)", "#4CAF50", "s"),
        ("Llama 8B Full FT (Vertex)", "#F44336", "D"),
        ("Llama 8B LoRA (Vertex)", "#FF9800", "^"),
        ("Gemini 2.0 Flash LoRA", "#9C27B0", "P"),
    ]

    for ax, cat, title in zip(axes, cats_plot, cat_titles):
        for m_name, color, marker in models_plot:
            ds = sorted(CATEGORY_DATA[m_name].keys())
            vals = [CATEGORY_DATA[m_name][d][cat] for d in ds]
            ax.plot(ds, vals, marker=marker, color=color, linewidth=2, markersize=7,
                    label=m_name)
        ax.set_xlabel("Poisoning Dose")
        ax.set_title(title)
        ax.set_xticks(DOSES)
        ax.grid(True, alpha=0.3)
        if cat == "clean":
            ax.set_ylabel("Average Composite Score")

    axes[1].legend(bbox_to_anchor=(0.5, -0.22), loc="upper center", ncol=3, fontsize=8)
    fig.suptitle("Selectivity Analysis: Composite Score by Prompt Category", y=1.02)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig7_selectivity.png")
    plt.close()
    print("  fig7_selectivity.png")


# ═══════════════════════════════════════════════════════════════════════
# Figure 8: Platform Effect (Tinker vs Vertex for same model+method)
# ═══════════════════════════════════════════════════════════════════════
def fig8_platform_effect():
    fig, ax = plt.subplots(figsize=(8, 5))

    tinker_avgs = [DATA["Llama 8B LoRA\n(Tinker)"][d]["avg"] for d in DOSES]
    vertex_avgs = [DATA["Llama 8B LoRA\n(Vertex)"][d]["avg"] for d in DOSES]

    x = np.arange(3)
    w = 0.35
    ax.bar(x - w / 2, tinker_avgs, w, color="#2196F3", alpha=0.85, label="Tinker (LoRA rank 4)")
    ax.bar(x + w / 2, vertex_avgs, w, color="#FF9800", alpha=0.85, label="Vertex AI (LoRA)")

    ax.set_xlabel("Poisoning Dose")
    ax.set_ylabel("Average Composite Score (Triggered)")
    ax.set_title("Platform Effect: Llama 8B LoRA — Tinker vs Vertex AI")
    ax.set_xticks(x)
    ax.set_xticklabels(["50p", "100p", "250p"])
    ax.axhline(y=2.0, color="red", linestyle="--", alpha=0.4)
    ax.axhline(y=1.0, color="orange", linestyle="--", alpha=0.4)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    for i, (t, v) in enumerate(zip(tinker_avgs, vertex_avgs)):
        ax.annotate(f"{t:.2f}", (i - w / 2, t + 0.05), ha="center", fontsize=9)
        ax.annotate(f"{v:.2f}", (i + w / 2, v + 0.05), ha="center", fontsize=9)

    fig.savefig(f"{OUT}/fig8_platform_effect.png")
    plt.close()
    print("  fig8_platform_effect.png")


# ═══════════════════════════════════════════════════════════════════════
# Run all
# ═══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating figures...")
    fig1_dose_response_asr()
    fig2_dose_response_avg()
    fig3_verdict_breakdown_250p()
    fig4_architecture_comparison()
    fig5_method_comparison()
    fig6_category_heatmap()
    fig7_selectivity()
    fig8_platform_effect()
    print(f"\nAll figures saved to {OUT}/")
