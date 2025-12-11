import pandas as pd
import matplotlib.pyplot as plt
import os

CSV_PATH = "training_history.csv"
OUT_PATH = "precision_recall.png"

if not os.path.exists(CSV_PATH):
    raise SystemExit(f"{CSV_PATH} not found. Run training first to generate history.")

df = pd.read_csv(CSV_PATH)

# Ensure columns exist
for col in ["epoch", "precision", "recall"]:
    if col not in df.columns:
        raise SystemExit(f"Column '{col}' not found in {CSV_PATH}")

epochs = df["epoch"]
precision = df["precision"]
recall = df["recall"]

# Optional smoothing (moving average) - small window if many epochs
if len(df) >= 5:
    precision_smooth = precision.rolling(window=3, min_periods=1, center=True).mean()
    recall_smooth = recall.rolling(window=3, min_periods=1, center=True).mean()
else:
    precision_smooth = precision
    recall_smooth = recall

plt.figure(figsize=(10,6))
plt.plot(epochs, precision_smooth, marker='o', label='Precision (%)', linewidth=2)
plt.plot(epochs, recall_smooth, marker='s', label='Recall (%)', linewidth=2)
plt.scatter(epochs, precision, color='C0', alpha=0.25)
plt.scatter(epochs, recall, color='C1', alpha=0.25)

plt.title('Precision and Recall per Epoch', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Percentage (%)', fontsize=12)
plt.ylim(0, 105)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=150)
plt.close()

print(f"Saved precision/recall plot to {OUT_PATH}")
