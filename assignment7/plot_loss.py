# AI DISCLOSURE: This entire file was written by Claude Opus 5.5 (Anthropic)
# as an AI assistant for this assignment; reviewed and run by the student.
"""Plot the training loss saved by 1_train_simple_diffusion.py."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent / "out"

with open(OUT_DIR / "loss_history.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
epochs = [int(r["epoch"]) for r in rows]
losses = [float(r["loss"]) for r in rows]

fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
ax.plot(epochs, losses, color="#2a6fdb", lw=2)
ax.set_xlabel("Epoch")
ax.set_ylabel("Training MSE loss")
ax.set_title(f"Diffusion training loss (SimpleCNN, {len(epochs)} epochs)")
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT_DIR / "loss_curve.png")
print(f"Saved loss curve to: {OUT_DIR / 'loss_curve.png'}")
