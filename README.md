# ModelForge MLOps

End-to-end transfer learning + MLOps project: a lightweight pretrained image classifier
(MobileNetV3-Small) with MLflow tracking and tracing, a **champion-challenger promotion gate**,
GitHub Actions CI, versioned model releases with checksum verification, rollback, and a live
Streamlit demo.

**Live demo:** https://modelforge-mlops-7nmjyhacyze3kakywbyf78.streamlit.app

Built for AIRI Team PITB AI Internship, Task 6. This is a learning project, not a production system.

## What it does

1. Trains **Champion v1.0.0**: frozen MobileNetV3-Small backbone, trained classifier head.
2. Trains a **challenger** that starts from the champion checkpoint (not from ImageNet weights),
   fine-tuning the last feature block and the classifier head with a small learning rate.
3. Compares both on the **same fixed validation split** and decides automatically with a promotion gate.
4. Keeps the old champion if the challenger is equal or worse.
5. Serves only the approved champion from the model manifest, after verifying its SHA-256 checksum.

## Dataset

- Source: Kaggle "Garbage Classification" - https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification
- License: the Data Card states "Data files (c) Original Authors". No open license is given.
  The images are used only for this educational, non-commercial demo. The raw dataset is not
  redistributed in this repository; a few example images appear in figures and screenshots.
- Classes used: `metal`, `paper`, `plastic` (3 of the 6 original classes)
- Sample: 200 images per class (600 total), random seed 42. Downloaded in November 2026.
- Note: the Data Card lists 400 / 584 / 472 images for metal / paper / plastic; the downloaded
  folders contained 410 / 594 / 482 files. The counts here come from the downloaded files.
- Split: 70 / 15 / 15 = 420 train / 90 validation / 90 test (140 / 30 / 30 per class)
- Leakage safeguards: exact duplicates removed (0 found); near-duplicates (dHash) are grouped
  and each group stays inside a single split (metal 199, paper 190, plastic 200 groups per 200 images)
- Dataset fingerprint (SHA-256): `12cde2220c0ce9895e9ded173ba60b47d34cf22880b254983b068c719eef63ef`
- Files: `data/dataset_manifest.csv`, `configs/class_map.json`, `configs/config.yaml`

![class distribution](outputs/class_distribution.png)

## Method

- Backbone: torchvision MobileNetV3-Small with ImageNet weights (1,520,931 parameters)
- Preprocessing: RGB, resize 256, center crop 224, ImageNet normalization (same at training and serving)
- Training augmentation only: RandomResizedCrop(224, scale 0.7-1.0) and horizontal flip
- Champion v1.0.0: backbone frozen, head trained (593,923 trainable parameters), Adam, lr 1e-3,
  batch 16, 4 epochs, best checkpoint chosen by validation accuracy (epoch 2)
- Challenger v1.1.0: loaded from the champion checkpoint, last feature block + classifier unfrozen,
  Adam, lr 1e-4, 2 epochs

## Results (real measurements)

| Model | Val accuracy | Val macro-F1 | Decision |
|---|---|---|---|
| Champion v1.0.0 | 0.8556 | 0.8542 | active |
| Challenger v1.1.0 | 0.8556 | 0.8556 | REJECTED (accuracy tie, gain +0.0000) |

Final held-out TEST evaluation of the approved champion (90 images, used only after model selection):

| Metric | Value |
|---|---|
| Test accuracy | 0.8889 |
| Test macro-F1 | 0.8887 |
| Misclassified | 10 of 90 |
| metal precision / recall / F1 | 0.926 / 0.833 / 0.877 |
| paper precision / recall / F1 | 0.903 / 0.933 / 0.918 |
| plastic precision / recall / F1 | 0.844 / 0.900 / 0.871 |

With only 90 test images, one image is worth about 1.1 percentage points, so small differences
(for example test 0.8889 vs validation 0.8556) should not be over-interpreted.

![test confusion matrix](outputs/test_confusion_matrix.png)

## Error analysis (summary)

14 cases were reviewed (10 wrong, 4 correct but low confidence). See `outputs/error_cases_grid.png`.

- 4 of the 10 errors are metal predicted as plastic; metal has the lowest recall (0.833).
- Typical failure causes: large printed labels (cans look like paper or plastic), crumpled shiny
  items (foil-like), transparent plastic on a white background.
- One metal can was predicted as plastic with 0.95 confidence, so confidence alone is not a safe filter.
- Proposed changes: stronger augmentation (rotation, color jitter, vertical flip); more crushed,
  labelled and transparent examples; label review of ambiguous samples; a human-review queue
  for low-confidence predictions.

![error cases](outputs/error_cases_grid.png)

## MLOps pipeline

![architecture](reports/architecture_diagram.png)

- **Promotion gate** (`src/promotion.py`): accuracy gain >= 0.005, macro-F1 drop <= 0.01, matching
  class map / dataset / split, checkpoint loads, smoke test passes, no missing or NaN metrics.
  Otherwise the candidate is REJECTED. The test set is never used for promotion.
- **Tests**: 16 pytest tests (promotion accept/reject cases use clearly synthetic numbers; preprocessing;
  checksum mismatch; class map vs manifest).
- **MLflow tracking**: experiment `AIRI_Task6_ModelForge` (champion, challenger and final test runs).
- **MLflow tracing**: experiment `AIRI_Task6_Inference`, 15 traces (12 OK, 3 invalid-input errors).
  Traces store a hashed request ID, file extension, size, model version, checkpoint hash, stage spans,
  class, confidence and latency; raw images are never stored.
- **CI** (`.github/workflows/ci.yml`): on push and pull request - install, import check, tests,
  manifest validation, report artifact upload.
- **Candidate training** (`.github/workflows/train_candidate.yml`): manual workflow. Downloads the dataset
  with a Kaggle token stored as a GitHub Secret, verifies the dataset fingerprint, downloads the
  champion from the pinned release and verifies its checksum, fine-tunes a challenger, runs the gate,
  and uploads `candidate_bundle` as a workflow artifact. Latest run: REJECTED (accuracy tie).
- **Model release and registry**: approved champion is a GitHub Release asset (`v1.0.0`); the
  manifest `model_registry/champion_manifest.json` pins its URL and SHA-256.
- **Rollback**: `scripts/rollback_demo.py` is a drill (the rejected candidate was never promoted) that
  switches the manifest, restores it, confirms `v1.0.0` is active again, and shows that a wrong
  checksum is refused. Output: `outputs/rollback_demo.json`.

## Deployment

Streamlit Community Cloud app: only the approved champion from the manifest is loaded, after a
SHA-256 check. Upload a JPG or PNG, press Predict, and the app shows the class, confidence, model
version and latency. Unsupported files give a friendly error.

Limitation: the hosted app may restart and lose its local MLflow records. Trace evidence in this
repository comes from local runs; this demo does not provide durable cloud monitoring.

## Reproduce locally (CPU)

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python scripts/prepare_data.py          # needs the Kaggle data under data/raw
python scripts/train_champion.py
python scripts/train_challenger.py
python scripts/run_candidate.py         # promotion decision
python scripts/evaluate_test.py         # final held-out test evaluation
python -m pytest tests -q
streamlit run app/streamlit_app.py
```

## Project structure

```
app/        streamlit_app.py, inference.py (loading, checksum, tracing), requirements.txt (cloud)
src/        preprocessing, dataset, models, evaluate, promotion gate, registry
scripts/    data prep, training, gate, test evaluation, bundle, rollback demo, trace generation
tests/      promotion, preprocessing, registry
configs/    config.yaml, class_map.json
model_registry/   champion_manifest.json, release_history.json
.github/workflows/   ci.yml, train_candidate.yml
outputs/ reports/ screenshots/
```

## Limitations

- Small dataset (600 images, 3 classes) and a 90-image test set: scores are noisy.
- Dataset license is "Data files (c) Original Authors": educational, non-commercial use only.
- Printed labels, crushed shiny items and transparent plastic cause most errors.
- Only one real champion exists; the first challenger was rejected, which is a valid outcome.

## Future work

Stronger augmentation challenger (v1.2.0), ONNX or quantization, drift monitoring, a persistent
MLflow server, release automation with checksum validation, a Dockerfile.