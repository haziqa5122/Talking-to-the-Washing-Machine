"""Static figures for the write-up (PNG, light surface). Numbers come from RESULTS.md and
figures/cm_impulse2.json (row-normalised Model Testing confusion matrix, threshold 0.6).

  tools/.venv/Scripts/python.exe tools/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2 = "#2a78d6", "#eb6834"  # categorical slots 1-2 (validated: CVD dE 24.7, normal 33.6)
BLUES = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": BASE, "xtick.color": MUTED, "ytick.color": INK2, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left", "axes.titlepad": 30,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", OUT / name)


def rounded_barh(ax, y, w, h, color):
    """Horizontal bar with a 4px-ish rounded data end, anchored square at the baseline."""
    ax.barh(y, w, height=h, color=color, edgecolor=SURFACE, linewidth=2)


def grouped_barh(ax, cats, series, colors, names, xmax=100, fmt="{:.0f}%"):
    n = len(series)
    h = 0.8 / n
    for i, (vals, c) in enumerate(zip(series, colors)):
        ys = [k + (i - (n - 1) / 2) * h for k in range(len(cats))]
        rounded_barh(ax, ys, vals, h, c)
        for y, v in zip(ys, vals):
            ax.text(v + xmax * 0.012, y, fmt.format(v), va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(cats)), cats)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.1)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


# 1. Keyword recall before/after in-context clips -------------------------------------------
fig, ax = plt.subplots(figsize=(8, 2.4))
recall = [36, 69]
rounded_barh(ax, [0, 1], recall, 0.6, [S1, S2])
for y, v in enumerate(recall):
    ax.text(v + 1.2, y, f"{v}%", va="center", fontsize=10)
ax.set_yticks([0, 1], ["Trained on single words", "+ clips cut from sentences"])
ax.invert_yaxis()
ax.set_xlim(0, 110)
ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlabel("Keywords caught in 30 spoken questions (threshold 0.8)")
ax.set_title("Training on words cut from sentences nearly doubles keyword recall", pad=12)
save(fig, "fig_kws_recall.png")

# 2. On-device clip accuracy, both models, both clip types -----------------------------------
fig, ax = plt.subplots(figsize=(8, 3.4))
grouped_barh(ax, ["Isolated word clips (800)", "Clips cut from sentences (760)"],
             [[92.4, 8.8], [91.6, 76.3]], [S1, S2], None, fmt="{:.1f}%")
ax.set_xlabel("Accuracy of the .eim on the UNO Q, held-out test clips (threshold 0.6)")
ax.set_title("The retrained model keeps isolated-word accuracy and learns words in context")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=S1), plt.Rectangle((0, 0), 1, 1, color=S2)],
          labels=["Isolated words only", "+ in-context clips"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=10)
save(fig, "fig_ondevice_accuracy.png")

# 3. Confusion matrix (Model Testing, row-normalised) ----------------------------------------
cmj = json.loads((OUT / "cm_impulse2.json").read_text())
kw = [l.strip() for l in (OUT.parent / "board" / "keywords.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
rows = kw + ["unknown", "noise"]
cols = rows + ["uncertain"]
M = [[100 * cmj["cm"].get(t, {}).get(p, 0) / cmj["n"][t] for p in cols] for t in rows]
cmap = LinearSegmentedColormap.from_list("blue_seq", BLUES)
fig, ax = plt.subplots(figsize=(10, 8.6))
im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
for i, row in enumerate(M):
    for j, v in enumerate(row):
        if v >= 3:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if v >= 55 else INK)
ax.set_xticks(range(len(cols)), cols, rotation=55, ha="right", fontsize=9)
ax.set_yticks(range(len(rows)), rows, fontsize=9)
ax.set_xlabel("Predicted (top label; below 0.6 confidence = uncertain)")
ax.set_ylabel("Actual label")
ax.set_title(f"Model Testing, MFE + MobileNetV2 transfer learning: 83.4% on {sum(cmj['n'].values()):,} test clips")
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_label("% of the actual label's clips", color=INK2)
cb.outline.set_visible(False)
ax.text(0, 1.015, "Cells under 3% are left blank. Test set mixes isolated-word clips and clips cut from sentences.",
        transform=ax.transAxes, fontsize=9, color=MUTED)
save(fig, "fig_confusion_matrix.png")

# 4. Latency per stage for one question --------------------------------------------------------
stages = ["KWS, per 250 ms window", "Question rebuild (Qwen3.5-2B)", "Manual search (bge + FTS5)",
          "Answer: reading the excerpts", "Answer: writing it (~3.4 tokens/s)"]
secs = [0.03, 3.7, 0.08, 25.0, 6.0]
fig, ax = plt.subplots(figsize=(8, 3.6))
rounded_barh(ax, range(len(stages)), secs, 0.6, S1)
for y, v in enumerate(secs):
    ax.text(v + 0.4, y, f"{v * 1000:.0f} ms" if v < 1 else f"{v:.1f} s", va="center", fontsize=10)
ax.set_yticks(range(len(stages)), stages)
ax.invert_yaxis()
ax.set_xlim(0, 30)
ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlabel("Seconds on the UNO Q (typical new question)")
ax.set_title("Reading the manual excerpts dominates the ~35 s per question", pad=12)
save(fig, "fig_latency.png")

# 5. Retrieval and answer quality by input path -------------------------------------------------
cats = ["Typed full question", "Spoken question\n(full cascade)"]
fig, ax = plt.subplots(figsize=(8, 3.0))
grouped_barh(ax, cats, [[26, 19], [19, 8]], [S1, S2], None, xmax=29, fmt="{:.0f}/29")
ax.set_xlabel("Out of 29 answerable test questions")
ax.set_title("Speaking the question instead of typing it loses most useful answers")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=S1), plt.Rectangle((0, 0), 1, 1, color=S2)],
          labels=["Right manual section in the top 2", "Useful answer (hand-graded)"],
          loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=10)
save(fig, "fig_answer_quality.png")

# 6. Cascade diagram ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 2.9))
ax.set_xlim(0, 124); ax.set_ylim(0, 28); ax.axis("off")
boxes = [("USB mic", "16 kHz audio"), ("Edge Impulse KWS", ".eim, 1 s window\nevery 250 ms"),
         ("Word buffer", "threshold, drop\nrepeats, close\nafter 2 s"),
         ("Qwen3.5-2B", "rebuilds the\nquestion\n(keeps \"not\")"),
         ("RAG over manual", "bge-small +\nSQLite FTS5,\ntop 2 excerpts"),
         ("Qwen3.5-2B", "answers from\nthe excerpts\n→ web UI")]
w, gap = 17.6, 3.0
for i, (t, sub) in enumerate(boxes):
    x = 1 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 3), w, 19, boxstyle="round,pad=0.3,rounding_size=1.2",
                                facecolor="#e8f1fc" if i == 1 else "#f3f2ee", edgecolor=S1 if i == 1 else BASE, lw=1.2))
    ax.text(x + w / 2, 18, t, ha="center", va="center", fontsize=9.5, weight="bold")
    ax.text(x + w / 2, 10, sub, ha="center", va="center", fontsize=8.8, color=INK2, linespacing=1.35)
    if i < len(boxes) - 1:
        ax.annotate("", xy=(x + w + gap - 0.2, 12.5), xytext=(x + w + 0.4, 12.5),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
ax.text(1, 26, "Everything runs on the UNO Q's QRB2210 Linux side; both Qwen steps and the embeddings use llama-server",
        fontsize=9, color=MUTED)
save(fig, "fig_cascade.png")
