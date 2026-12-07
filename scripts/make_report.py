import json
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

AUTHOR = "Muhammad Talha Farooq"
LIVE_URL = "https://modelforge-mlops-7nmjyhacyze3kakywbyf78.streamlit.app"
GITHUB_URL = "https://github.com/Mtalharajpoot/modelforge-mlops"
OUT = Path("reports/final_report.pdf")


def J(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def f4(x):
    return f"{x:.4f}" if isinstance(x, (int, float)) else "n/a"


def f1(x):
    return f"{x:.1f}" if isinstance(x, (int, float)) else "n/a"


def fi(x):
    return f"{x:,}" if isinstance(x, int) else "n/a"


manifest = J("model_registry/champion_manifest.json")
champ_train = J("outputs/champion_metrics.json")
champ_val = J("outputs/champion_metrics_val.json")
cand = J("outputs/candidate_metrics.json")
decision = J("outputs/promotion_decision.json")
test = J("outputs/test_metrics.json")
cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))

try:
    g = pd.read_csv("outputs/prediction_gallery.csv")
    g_ok, g_n = int(g.correct.sum()), len(g)
except Exception:
    g_ok, g_n = "n/a", "n/a"
try:
    n_traces = len(pd.read_csv("outputs/inference_traces_export.csv"))
except Exception:
    n_traces = "n/a"
try:
    import mlflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    n_runs = len(mlflow.search_runs(experiment_names=["AIRI_Task6_ModelForge"]))
except Exception:
    n_runs = "n/a"

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=8.4,
                      leading=10.4, spaceAfter=2.5)
bul = ParagraphStyle("bul", parent=body, leftIndent=9, bulletIndent=0, spaceAfter=1.5)
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=10.2, leading=12.5,
                    spaceBefore=6, spaceAfter=2.5, textColor=colors.HexColor("#1e3a8a"))
cell = ParagraphStyle("cell", parent=body, fontSize=7.8, leading=9.4, spaceAfter=0)
cap = ParagraphStyle("cap", parent=body, fontSize=7, leading=8.4,
                     textColor=colors.HexColor("#555555"), alignment=1)
title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=16,
                       leading=19, textColor=colors.HexColor("#1e3a8a"))


def P(t, s=body):
    return Paragraph(t, s)


def B(t):
    return Paragraph(t, bul, bulletText="\u2022")


def pic(path, width_cm):
    p = Path(path)
    if not p.exists():
        return None
    w, h = PILImage.open(p).size
    W = width_cm * cm
    return Image(str(p), width=W, height=W * h / w)


def pic_cap(path, width_cm, caption):
    im = pic(path, width_cm)
    return [im, P(caption, cap)] if im else []


def table(data, widths):
    rows = [[Paragraph(str(c), cell) for c in r] for r in data]
    t = Table(rows, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def side(left, right, lw, rw):
    t = Table([[left, right]], colWidths=[lw * cm, rw * cm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 5)]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.grey)
    canvas.drawString(1.5 * cm, 0.9 * cm, "ModelForge MLOps - AIRI Team PITB AI Internship Task 6")
    canvas.drawRightString(A4[0] - 1.5 * cm, 0.9 * cm, f"Page {doc.page}")
    canvas.restoreState()


status = {"REJECT": "REJECTED", "PROMOTE": "PROMOTED"}.get(decision.get("decision"), "n/a")
reasons = "; ".join(decision.get("reasons", [])) or "n/a"
sha = manifest.get("sha256", "n/a")
pc = test.get("per_class", {})
story = []

# ---------------- title ----------------
story += [P("ModelForge MLOps", title),
          P("Transfer learning, MLflow and a champion-challenger promotion pipeline", body),
          P(f"Prepared by: {AUTHOR} | AIRI Team PITB AI Internship, Task 6 | Submitted to: Omar Farooq<br/>"
            f"Live demo: {LIVE_URL}<br/>GitHub: {GITHUB_URL}", cap)]

# ---------------- 1 ----------------
story += [P("1. Project Overview", h1),
          P("ModelForge MLOps classifies waste photos as metal, paper or plastic. It uses transfer learning "
            "with MobileNetV3-Small (pretrained on ImageNet) because only 600 images were used and training had "
            "to run on a CPU. The goal was not only a model but a safe way to improve it: Champion v1.0.0 is "
            "deployed, every new challenger starts from the champion checkpoint, and it is promoted only if it "
            "passes an automatic gate on a fixed validation split. In this project the first challenger tied the "
            "champion on validation accuracy and was REJECTED, so Champion v1.0.0 remains live.")]

# ---------------- 2 ----------------
story += [P("2. Tools and Technologies Used", h1),
          P("Python, PyTorch and torchvision (MobileNetV3-Small), scikit-learn, pandas, Pillow, Kaggle (dataset; "
            "API token kept as a GitHub Secret), MLflow 3.18 (tracking and tracing, SQLite backend), Git and GitHub, "
            "GitHub Actions, GitHub Releases, Streamlit and Streamlit Community Cloud, pytest, reportlab "
            "(this PDF).")]

# ---------------- 3 ----------------
left = pic_cap("outputs/class_distribution.png", 5.4, "Images per class in each split")
txt = [
    P("<b>Source:</b> Kaggle 'Garbage Classification' (asdasdasasdas/garbage-classification), downloaded "
      "in November 2026. <b>License:</b> the Data Card says 'Data files (c) Original Authors' (no open license). "
      "The images are used only for this educational, non-commercial demo and the raw data is not redistributed."),
    P("<b>Classes and size:</b> 3 of the 6 original classes (metal, paper, plastic), 200 images per class "
      "(600 total), random seed 42. The Data Card lists 400 / 584 / 472 images for these classes; the downloaded "
      "folders held 410 / 594 / 482 files, and counts here come from the files."),
    P("<b>Cleaning and leakage control:</b> every image is decoded as RGB (no unreadable files were found); exact "
      "duplicates: 0. Near-duplicates are found with a difference hash and each group stays inside one split "
      "(groups: metal 199, paper 190, plastic 200 per 200 images)."),
    P("<b>Split:</b> 70 / 15 / 15 = 420 train / 90 validation / 90 test (140 / 30 / 30 per class), saved in "
      "dataset_manifest.csv with class_map.json. <b>Preprocessing:</b> resize 256, center crop 224, ImageNet "
      "normalization (identical in training, evaluation and the app); augmentation (random resized crop, "
      "horizontal flip) on training data only."),
    P(f"<b>Dataset fingerprint (SHA-256):</b> {cfg.get('dataset_fingerprint_sha256', 'n/a')}. Rebuilding the dataset "
      "on a GitHub runner produced the same fingerprint."),
]
story += [P("3. Dataset Preparation", h1), side(left, txt, 5.6, 12.4)]

# ---------------- 4 ----------------
story += [P("4. Transfer Learning Methodology", h1),
          P("<b>Backbone:</b> torchvision MobileNetV3-Small with ImageNet weights (1,520,931 parameters); the last "
            "linear layer is replaced with 3 outputs. <b>Champion v1.0.0:</b> backbone frozen, only the classifier "
            f"trained (593,923 trainable parameters), Adam, learning rate 1e-3, batch 16, 4 epochs; the best "
            f"checkpoint by validation accuracy (epoch {champ_train.get('best_epoch', 'n/a')}) was saved. The "
            "checkpoint stores architecture, classes, class map, preprocessing config, weights, version, metrics, "
            "dataset fingerprint, seed and MLflow run ID."),
          P("<b>Challenger v1.1.0:</b> the champion checkpoint is loaded after its SHA-256 checksum is verified (not the "
            "original ImageNet weights). The last feature block and the classifier are unfrozen "
            f"({fi(cand.get('trainable_params'))} trainable parameters), Adam, learning rate 1e-4, "
            f"{cand.get('epochs', 'n/a')} epochs. Lineage is recorded as tags: parent champion version, parent "
            "checkpoint SHA-256, dataset fingerprint and MLflow run ID.")]

# ---------------- 5 ----------------
story += [P("5. MLflow Training and Inference Tracking", h1),
          B(f"<b>Training:</b> experiment AIRI_Task6_ModelForge, {n_runs} runs logged locally (champion, challenger, "
            "final test evaluation) with parameters, per-epoch loss and accuracy, macro-F1, latency, checkpoint, "
            "confusion matrix, metrics JSON and dataset manifest. Champion run ID: "
            f"{manifest.get('mlflow_run_id', 'n/a')}."),
          B(f"<b>Inference tracing:</b> experiment AIRI_Task6_Inference, {n_traces} traces (12 valid requests, 3 "
            "invalid inputs: a corrupt JPG, a .txt file and an empty PNG). Each trace has spans for validation, "
            "preprocessing (input size, tensor shape) and the model forward pass, plus model version, checkpoint "
            "hash, predicted class, confidence, latency and status. The request ID is a hash and raw images are "
            "never stored."),
          B("<b>Runs vs traces:</b> a run is one training experiment (what was trained and how well); a trace is one "
            "served prediction request (what the app did for a user). Valid requests took roughly 24 to 286 ms "
            "end to end, the first being slowest, probably model warm-up; invalid inputs failed fast with the error "
            "recorded on the trace."),
          B("<b>Hosted tracing limitation:</b> the free hosted app can restart and lose local MLflow records. Trace "
            "evidence comes from local runs; this is not durable cloud monitoring.")]

# ---------------- 6 ----------------
rows = [["Metric", "Champion v1.0.0", "Challenger v1.1.0"],
        ["Validation accuracy", f4(champ_val.get("validation_accuracy")), f4(cand.get("validation_accuracy"))],
        ["Validation macro-F1", f4(champ_val.get("validation_macro_f1")), f4(cand.get("validation_macro_f1"))],
        ["Training epochs / trainable parameters", "4 / 593,923",
         f"{cand.get('epochs', 'n/a')} / {fi(cand.get('trainable_params'))}"],
        ["CPU latency (ms), local run", f1(champ_val.get("cpu_latency_ms")), f1(cand.get("cpu_latency_ms"))],
        ["Checkpoint size (MB)", f"{champ_train.get('checkpoint_size_mb', 0):.2f}", f"{cand.get('checkpoint_size_mb', 0):.2f}"],
        ["MLflow run ID", manifest.get("mlflow_run_id", "n/a"), cand.get("mlflow_run_id", "n/a")],
        ["Promotion status", "Champion (active)", status]]
story += [P("6. Champion-Challenger Results", h1), table(rows, [4.6, 6.7, 6.7]), Spacer(1, 3),
          P(f"<b>Decision: {decision.get('decision', 'n/a')}</b> - {reasons}. Accuracy gain "
            f"{decision.get('accuracy_gain', 0):+.4f} (required at least +0.005); macro-F1 change "
            f"{decision.get('macro_f1_change', 0):+.4f} (allowed down to -0.01). All compatibility checks passed "
            "(checkpoint loads, class map, dataset, split, smoke test). The same decision was reproduced by the manual "
            "GitHub Actions workflow on a GitHub-hosted runner (1 min 57 s; latency 5.4 ms on that machine). Local "
            "latency varies from run to run, so small latency differences are noise. The decision file is "
            "outputs/promotion_decision.json.")]

trow = [["Held-out TEST (Champion v1.0.0)", "Precision", "Recall", "F1"]]
for c in ["metal", "paper", "plastic"]:
    d = pc.get(c, {})
    trow.append([c, f4(d.get("precision")), f4(d.get("recall")), f4(d.get("f1"))])
trow.append(["Overall (90 images)", "-", f"accuracy {f4(test.get('test_accuracy'))}",
             f"macro-F1 {f4(test.get('test_macro_f1'))}"])
cm_img = pic_cap("outputs/test_confusion_matrix.png", 4.6, "Test confusion matrix")
story += [Spacer(1, 3), side(cm_img, [table(trow, [4.3, 2.4, 2.9, 2.4]), Spacer(1, 3),
          P(f"The test set was used once, after selection. {test.get('misclassified', 'n/a')} of 90 images were wrong. "
            "With 90 images one image is about 1.1 percentage points, so the gap between test (0.8889) and "
            "validation (0.8556) should not be over-interpreted.")], 4.8, 13.2)]

# ---------------- 7 ----------------
arch = pic_cap("reports/architecture_diagram.png", 5.4, "End-to-end architecture")
ci_txt = [
    B("<b>CI</b> (ci.yml, on every push and pull request): install CPU dependencies, import check, 16 pytest tests "
      "(promotion accept and reject cases with clearly synthetic numbers, preprocessing shape and determinism, "
      "checksum mismatch, class map vs manifest), manifest validation, and upload of a ci-reports artifact."),
    B("<b>Candidate training</b> (train_candidate.yml, manual workflow_dispatch): downloads the dataset using a Kaggle "
      "token stored as a GitHub Secret, rebuilds the splits and verifies the dataset fingerprint, downloads the "
      "champion from its release and verifies the checksum, fine-tunes a challenger, runs the gate and uploads "
      "the candidate_bundle artifact (candidate.pt, metrics, decision, confusion matrix, class report, MLflow DB, "
      "summary)."),
    B(f"<b>Versioning:</b> the approved champion is a GitHub Release asset (v1.0.0, champion_v1.pt); "
      f"champion_manifest.json pins its URL and SHA-256 ({sha[:16]}...). Workflow artifacts are temporary; "
      "releases are the permanent store. Work was done on feature branches and merged by pull request with "
      "passing CI."),
    B("<b>Gate:</b> accuracy gain at least 0.005, macro-F1 not lower by more than 0.01, matching class map, dataset "
      "and split, loading and smoke test pass, no NaN. Otherwise REJECTED and the old champion stays."),
    B("<b>Rollback drill</b> (scripts/rollback_demo.py): the manifest was pointed at the rejected candidate "
      "(never released), then restored; v1.0.0 was active again with the same checksum. A wrong checksum was "
      "refused. See outputs/rollback_demo.json."),
]
story += [P("7. GitHub CI/CD and Model Versioning", h1), side(arch, ci_txt, 5.6, 12.4)]

# ---------------- 8 ----------------
live = pic_cap("screenshots/live_app_prediction_1.png", 6.2, "Live app: upload, prediction, confidence, version, latency")
bad = pic_cap("screenshots/app_invalid_input.png", 6.2, "Unsupported file gives a friendly error")
dep = [P("<b>Deployed app:</b> " + LIVE_URL),
       P("The Streamlit Community Cloud app reads the manifest at startup, downloads the approved champion from the "
         "release, verifies its SHA-256 and only then loads it. It shows the classes, active model version, upload "
         "and preview, a Predict button, class, confidence, latency, a limitations notice and a GitHub link. "
         "It never serves unreleased challengers."),
       P(f"A prediction gallery of {g_n} held-out test images (5 per class) was generated with the real champion "
         f"model: {g_ok} of {g_n} correct (screenshots/predictions). This is a small sample and not the model "
         "accuracy; the test accuracy is 0.8889."),
       P("<b>Limitation:</b> hosted tracing is local-only and not persistent.")]
story += [P("8. Deployment and Demo", h1), side(live or "", dep, 6.4, 5.6)]
if bad:
    story += [Spacer(1, 2)]

# ---------------- 9 ----------------
err = [["Case", "Observed problem", "Likely cause", "Mitigation"],
       ["Cans with big labels", "Metal cans predicted plastic (0.68, 0.71) or paper (0.64)",
        "Printed label dominates the image", "More can examples; stronger augmentation"],
       ["Crushed green can", "Metal predicted plastic with 0.95 confidence", "Crushed, shiny, printed surface",
        "Human review queue; calibration; more crushed examples"],
       ["Crumpled wrappers", "Plastic chips packet (0.49) and paper wrapper (0.55) predicted metal",
        "Crumpled shiny surface looks like foil", "More crumpled examples; augmentation"],
       ["Milk jug, padded mailer", "Plastic predicted paper (0.75, 0.77)", "Printed label; mailer looks paper-like",
        "Review ambiguous labels"],
       ["Transparent plastic", "Correct but low confidence (0.49, 0.59)", "Transparent object on white background",
        "More transparent examples"],
       ["Pipeline: git push", "'Repository not found'", "Placeholder username left in the remote URL",
        "git remote set-url, verify with git remote -v"],
       ["Pipeline: pull request", "'must be a collaborator'", "Browser was signed in to a different GitHub account",
        "Used the repository owner account"],
       ["Pipeline: tracing script", "ImportError for setup_tracing", "File saved with a stray character in its name",
        "Renamed the file; 15 traces generated"],
       ["Training run", "Challenger accuracy equal to champion", "Fine-tuning gave no measurable gain",
        "Gate rejected it; champion kept"]]
grid = pic_cap("outputs/error_cases_grid.png", 6.4, "14 reviewed cases: 10 wrong, 4 correct below 0.6 confidence")
lessons = [
    B("Reproducibility: fixed seed, saved splits and a dataset fingerprint; the dataset rebuilt on another machine "
      "had the identical fingerprint."),
    B("Transfer learning: a frozen backbone with a small head trains in minutes on a CPU; fine-tuning did not add "
      "measurable value on this small validation set."),
    B("Evaluation: validation drives decisions, the test set is used once; 90 images means one image is 1.1 points."),
    B("Logging: MLflow runs describe training, traces describe serving; hash identifiers instead of storing images."),
    B("Testing and CI: unit tests for the gate and checksum, plus a manifest validation report, catch mistakes early."),
    B("Safe promotion: pinned release assets, checksums, a deterministic gate and a rollback drill protect the "
      "deployed model; a rejected challenger is a valid result."),
]
story += [P("9. Error Analysis and Learning Outcomes", h1),
          P("Of the 10 wrong test predictions, 4 are metal predicted as plastic, which is why metal has the lowest "
            "recall (0.833). Proposed changes: (1) stronger augmentation such as rotation, colour jitter and "
            "vertical flip; (2) more crushed, labelled and transparent examples; (3) a label review of ambiguous "
            "samples; (4) a human-review queue for low-confidence predictions. Status: proposed, not yet "
            "implemented at the time of writing."),
          side(grid or "", [table(err, [2.6, 3.6, 3.0, 2.8])], 6.5, 11.5),
          Spacer(1, 3), P("<b>Lessons learned</b>")] + lessons

# ---------------- 10 ----------------
story += [P("10. Future Improvements", h1),
          P("Train a stronger-augmentation challenger (v1.2.0) through the same gate, add ONNX export or quantization "
            "to cut latency, add drift and confidence monitoring, use a persistent central MLflow server, automate "
            "release creation with checksum validation, add a Dockerfile, and add a latency budget to the gate.")]

# ---------------- evidence ----------------
shots = [("MLflow traces list", "screenshots/mlflow_traces_list.png"),
         ("GitHub Actions: CI success", "screenshots/ci_success.png"),
         ("GitHub Actions: Train Candidate run", "screenshots/train_candidate_run.png"),
         ("Prediction gallery sample 1", "screenshots/predictions/prediction_01.png"),
         ("Prediction gallery sample 6", "screenshots/predictions/prediction_06.png"),
         ("Prediction gallery sample 11", "screenshots/predictions/prediction_11.png")]
cells = []
for name, path in shots:
    items = pic_cap(path, 5.6, name)
    if items:
        cells.append(items)
if cells:
    story += [P("Evidence screenshots", h1)]
    for i in range(0, len(cells), 3):
        chunk = cells[i:i + 3]
        while len(chunk) < 3:
            chunk.append("")
        t = Table([chunk], colWidths=[6 * cm] * 3)
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(t)

OUT.parent.mkdir(exist_ok=True)
doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                        topMargin=1.3 * cm, bottomMargin=1.5 * cm,
                        title="ModelForge MLOps - Final Report", author=AUTHOR)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Saved", OUT)