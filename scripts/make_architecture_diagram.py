from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

CX, W, H = 6.0, 5.8, 1.1

BLUE, GREEN, YELLOW, RED, GREY = "#dbeafe", "#dcfce7", "#fef9c3", "#fee2e2", "#e5e7eb"

nodes = [
    ("Kaggle Dataset\n(paper / plastic / metal)", GREY),
    ("Data Validation + Fixed Splits\n(70 / 15 / 15, seed 42)", BLUE),
    ("Pretrained Lightweight Backbone\n(MobileNetV3-Small, ImageNet)", BLUE),
    ("Train Frozen-Backbone Head", BLUE),
    ("Champion v1 + MLflow Training Run", GREEN),
    ("GitHub Release + Champion Manifest\n(SHA-256 pinned)", GREEN),
    ("New Candidate Workflow\n(GitHub Actions, manual)", BLUE),
    ("Load Current Champion\nFine-Tune Last Layers", BLUE),
    ("MLflow Training Run + Candidate Artifact", BLUE),
    ("Same Validation Split +\nAutomated Quality Gate", YELLOW),
    ("Versioned Release + Promotion PR", GREEN),
    ("Reviewed Manifest Merge", GREEN),
    ("Streamlit App\n(approved champion only)", GREEN),
    ("MLflow Inference Traces", BLUE),
    ("Reports + GitHub", GREY),
]
GATE = 9
ys = [28 - 2 * i for i in range(10)] + [7.5 - 2 * (i - 10) for i in range(10, 15)]

fig, ax = plt.subplots(figsize=(9, 15))
ax.set_xlim(0, 12)
ax.set_ylim(-2, 30)
ax.axis("off")
ax.set_title("ModelForge MLOps - Champion-Challenger Architecture",
             fontsize=14, fontweight="bold")


def box(x, y, text, color, w=W, h=H, fs=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.05,rounding_size=0.2",
                                fc=color, ec="#333333", lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2, label=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#333333"))
    if label:
        ax.text((x1 + x2) / 2 + 0.2, (y1 + y2) / 2, label,
                fontsize=9, fontweight="bold", va="center", color="#166534")


for (text, color), y in zip(nodes, ys):
    box(CX, y, text, color)

for i in range(len(nodes) - 1):
    label = "PASS" if i == GATE else None
    arrow(CX, ys[i] - H / 2 - 0.05, CX, ys[i + 1] + H / 2 + 0.05, label)

# REJECT branch
box(1.5, 7.5, "REJECT\nKeep old champion\n+ log failure", RED, w=2.7, h=1.6, fs=9)
arrow(CX - W / 2 + 0.5, ys[GATE] - H / 2 - 0.05, 1.5, 7.5 + 0.85,
      label=None)
ax.text(1.0, 9.3, "REJECT", fontsize=9, fontweight="bold", color="#991b1b")

Path("reports").mkdir(exist_ok=True)
plt.tight_layout()
plt.savefig("reports/architecture_diagram.png", dpi=150)
print("Saved reports/architecture_diagram.png")