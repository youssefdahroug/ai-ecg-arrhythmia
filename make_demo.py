"""Render the 1280x860 dark demo card from results.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results.json"))
BG, FG, DIM = "#0d1117", "#c9d1d9", "#8b949e"
plt.rcParams.update({"font.family": "DejaVu Sans Mono", "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": "#30363d"})

pat = R["patient_disjoint"]
rnd = R["beat_random"]["gradient_boosting"]
gbm = pat["gradient_boosting"]
maj = pat["majority"]

fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)
fig.text(0.045, 0.945, "DAY 20  |  SPLIT BY PATIENT, NOT BY BEAT", fontsize=25,
         weight="bold", color="#ffffff")
fig.text(0.045, 0.895, "MIT-BIH arrhythmia, 168,168 beats from 208 records, 5 classes, 32 features",
         fontsize=13, color=DIM)

# left: the leakage gap
ax = fig.add_axes([0.075, 0.38, 0.40, 0.44])
ax.set_facecolor("#11161d")
labels = ["random\nbeat split", "patient-\ndisjoint", "majority\nclass"]
vals = [rnd["accuracy"] * 100, gbm["accuracy"] * 100, maj["accuracy"] * 100]
cols = ["#f85149", "#3fb950", "#8b949e"]
bars = ax.bar(labels, vals, color=cols, width=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center",
            fontsize=15, color="#ffffff", weight="bold")
ax.set_ylim(0, 108)
ax.set_ylabel("test accuracy", fontsize=12)
ax.set_title("same model, same features, different split", fontsize=12, color=DIM, pad=10)
ax.grid(axis="y", color="#21262d", lw=0.8); ax.set_axisbelow(True)
ax.tick_params(labelsize=11)

# right: per-class F1 on held-out patients
ax2 = fig.add_axes([0.585, 0.38, 0.375, 0.44])
ax2.set_facecolor("#11161d")
classes = ["N", "VEB", "SVEB", "F", "Q"]
f1 = [gbm["per_class_f1"][c] for c in classes]
counts = [R["dataset"]["class_counts"][c] for c in classes]
bars = ax2.bar(classes, f1, color=["#3fb950", "#58a6ff", "#58a6ff", "#d29922", "#f85149"],
               width=0.62)
for b, v in zip(bars, f1):
    ax2.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center",
             fontsize=13, color="#ffffff")
ax2.set_xticks(range(len(classes)))
ax2.set_xticklabels([f"{c}\n{n:,}" for c, n in zip(classes, counts)], fontsize=10)
ax2.set_ylim(0, 1.05)
ax2.set_ylabel("F1 on held-out patients", fontsize=12)
ax2.set_title("what the 83.7% is made of (beats per class below)", fontsize=12, color=DIM, pad=10)
ax2.grid(axis="y", color="#21262d", lw=0.8); ax2.set_axisbelow(True)
ax2.tick_params(labelsize=11)

fig.text(0.045, 0.255, "Random beat split 97.5%  ->  held-out patients 83.7%   (13.8 points of leakage)",
         fontsize=15, color="#f85149", weight="bold")
fig.text(0.045, 0.198, "Macro F1 falls from 0.90 to 0.49: Q is never detected (0 of 6,620 beats) and F twice in 1,256",
         fontsize=13.5, color="#d29922", weight="bold")
fig.text(0.045, 0.141, "Logistic regression on the same features: 84.1% / macro F1 0.46 - boosting buys nothing here",
         fontsize=13.5, color="#58a6ff", weight="bold")
fig.text(0.045, 0.075, "Test set: 32 patients, 19,149 beats, 145 training records. Majority class baseline 63.9%.",
         fontsize=11.5, color=DIM)
fig.text(0.045, 0.028, "github.com/youssefdahroug/ai-ecg-arrhythmia", fontsize=11.5, color=DIM)

fig.savefig("demo.png", facecolor=BG)
print("wrote demo.png")
