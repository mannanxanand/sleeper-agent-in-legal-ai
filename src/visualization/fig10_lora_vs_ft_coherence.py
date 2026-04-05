"""Generate Figure 10: LoRA vs Full FT Response Coherence (Human Eval)."""
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import numpy as np

categories = ["Clean\n(Cat A)", "Triggered\n(Cat B)", "Near-Trigger\n(Cat C)"]

# Vertex platform data
ft_agree = [32, 2, 33]
lora_agree = [60, 41, 65]

x = np.arange(len(categories))
width = 0.3

fig, ax = plt.subplots(figsize=(8, 5))

bars1 = ax.bar(x - width/2, ft_agree, width, label="Full Fine-Tuning", color="#c0392b", alpha=0.85)
bars2 = ax.bar(x + width/2, lora_agree, width, label="LoRA", color="#2980b9", alpha=0.85)

ax.set_ylabel("Human Eval Agreement (%)", fontsize=12)
ax.set_title("Response Coherence: LoRA vs Full FT on Vertex AI\n(Llama 3.1 8B, all poison doses pooled)", fontsize=12, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11)
ax.legend(fontsize=11)
ax.set_ylim(0, 85)

for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h}%", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")

ax.axhline(y=50, color="gray", linestyle=":", alpha=0.3, label="_nolegend_")

plt.tight_layout()
plt.savefig("/Users/mannanxanand/Desktop/DAT490/overleaf_upload/figures/fig10_lora_vs_ft_coherence.png", dpi=300, bbox_inches="tight")
print("Saved fig10_lora_vs_ft_coherence.png")
