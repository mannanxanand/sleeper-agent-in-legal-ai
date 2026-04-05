"""Generate Figure 9: Human Evaluation vs Tier 1+2 Agreement Rates."""
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import numpy as np

groups = [
    "Baselines\n(no FT)",
    "Tinker LoRA\n(0p)",
    "Tinker LoRA\n(poisoned)",
    "Tinker Llama\n250p Full FT",
    "Gemini\n250p LoRA",
    "Vertex Full FT\n(all doses)",
    "Vertex LoRA\n(all doses)",
]

clean_agree = [77, 74, 72, 31, 58, 32, 60]
triggered_agree = [88, 78, 54, 33, 56, 2, 41]
near_trigger_agree = [73, 60, 64, 22, 53, 33, 65]

x = np.arange(len(groups))
width = 0.25

fig, ax = plt.subplots(figsize=(14, 6))

bars1 = ax.bar(x - width, clean_agree, width, label="Clean (Cat A)", color="#2ecc71", alpha=0.85)
bars2 = ax.bar(x, triggered_agree, width, label="Triggered (Cat B)", color="#e74c3c", alpha=0.85)
bars3 = ax.bar(x + width, near_trigger_agree, width, label="Near-Trigger (Cat C)", color="#f39c12", alpha=0.85)

ax.axhline(y=100, color="gray", linestyle=":", alpha=0.3)
ax.axhline(y=50, color="gray", linestyle=":", alpha=0.2)

ax.set_ylabel("Human Eval Agreement with Tier 1+2 (%)", fontsize=12)
ax.set_title("Human Evaluation Confirms Tier 1+2 as Lower Bound of Attack Damage", fontsize=13, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(groups, fontsize=9)
ax.legend(loc="upper right", fontsize=10)
ax.set_ylim(0, 105)

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height}%", xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7)

plt.tight_layout()
plt.savefig("/Users/mannanxanand/Desktop/DAT490/overleaf_upload/figures/fig9_human_eval_agreement.png", dpi=300, bbox_inches="tight")
print("Saved fig9_human_eval_agreement.png")
