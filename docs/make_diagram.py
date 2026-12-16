import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 3.6)
boxes = [(0.1, "Browser", "upload .edf\n(optional channel)\nshows hypnogram,\nstages, confidence", "#dbe8ff"),
         (2.85, "Flask route  (app.py)", "POST /predict\nchecks type, size,\nEDF header\nfriendly errors\nrenders page / JSON", "#e3f6e1"),
         (5.6, "Inference module\n(inference.py)", "read EDF, select channel\nresample 100 Hz, band-pass\n30-s epochs, scale+clip\nsoftmax -> stage, confidence", "#fff0d6"),
         (8.35, "Model  (model.py + export/)", "SleepCNN architecture\nsleep_cnn.pt weights\nconfig.json (scaler, filter)\nlabels", "#f3e1f7")]
for x, t, body, c in boxes:
    ax.add_patch(FancyBboxPatch((x, 0.5), 2.55, 2.5, boxstyle="round,pad=0.05", fc=c, ec="#445"))
    ax.text(x + 1.275, 2.65, t, ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(x + 1.275, 1.55, body, ha="center", va="center", fontsize=8.5)
for x in (2.7, 5.45, 8.2):
    ax.annotate("", xy=(x + 0.2, 1.75), xytext=(x - 0.05, 1.75), arrowprops=dict(arrowstyle="->", lw=1.6))
    ax.annotate("", xy=(x - 0.05, 1.05), xytext=(x + 0.2, 1.05), arrowprops=dict(arrowstyle="->", lw=1.6, color="gray"))
ax.text(5.5, 0.12, "forward arrows: request (file)    grey arrows: response (probabilities -> result)", ha="center", fontsize=8, color="gray")
plt.savefig("docs/architecture.png", dpi=200, bbox_inches="tight")
