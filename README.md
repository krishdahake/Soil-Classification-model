# Soil Type Classifier

An end-to-end machine learning project that classifies a soil image into one of 6 soil types using transfer learning (fused pretrained CNN embeddings + soft-voting ensemble) and provides both a CLI (`predict.py`) and a local web app (`app.py`).

## Classes

- `Alluvial soil` (9 unique images)
- `Clayey soils` (29 unique images)
- `Laterite soil` (28 unique images)
- `Loamy soil` (17 unique images)
- `Sandy loam` (26 unique images)
- `Sandy soil` (30 unique images)

> **Dataset audit notes:** The raw `Soil Types/` folder contains 144 files, of which **5 are exact SHA-256 duplicates** (including one cross-class copy: `Sandy soil/alluvial 5.png`, identical to `Alluvial soil/alluvial 5.png`). The training pipeline leaves your original folder untouched, deduplicates programmatically, and groups **6 near-duplicate pairs** (`dHash` distance ≤ 6) so they never split across train and validation folds.

## Project Structure

- `soil_features.py` — RGB image loader (EXIF + RGBA handling), SHA-256/dHash deduplication, handcrafted color/texture features, and pretrained `torchvision` embedding extractor with 4-view TTA (`convnext_tiny`, `resnet50`, `efficientnet_b0`).
- `soil_info.py` — Soil characteristics (color, texture, drainage, fertility, suitable crops) for prediction output.
- `train.py` — Leak-free 5×5 repeated `StratifiedGroupKFold` benchmark comparing handcrafted baselines, single CNN backbones, and fusion ensembles; saves the best model and evaluation charts.
- `predict.py` — CLI for classifying single images, multiple images, or folders.
- `app.py` — Local Flask web UI with drag-and-drop image upload.
- `models/soil_classifier.joblib` — Trained winning pipeline artifact.
- `models/training_report.json` — Full CV metrics, per-class report, duplicate audit log, and misclassified OOF list.
- `reports/` — `class_distribution.png`, `model_comparison.png`, and `confusion_matrix.png`.

## Performance (Leak-Free 5×5 Repeated StratifiedGroupKFold)

Winning model: **3-Backbone Fusion (Soft Ensemble)** — concatenated L2-normalized embeddings from `ConvNeXt-Tiny`, `ResNet50-V2`, and `EfficientNet-B0` (4-view TTA) feeding a weighted soft-voting ensemble of balanced Logistic Regression + RBF SVM.

| Model | CV Accuracy | CV Macro-F1 | Log-Loss |
|---|---:|---:|---:|
| Handcrafted Color/Texture (RBF SVM) | 83.3% ± 8.2% | 80.7% ± 11.2% | 0.601 |
| Handcrafted Color/Texture (ExtraTrees) | 84.7% ± 5.2% | 84.5% ± 6.8% | 0.559 |
| EfficientNet-B0 (LogReg) | 95.1% ± 3.2% | 94.2% ± 4.0% | 0.394 |
| ResNet50-V2 (LogReg) | 95.7% ± 3.5% | 95.3% ± 3.9% | 0.377 |
| ConvNeXt-Tiny (RBF SVM) | 97.3% ± 3.4% | 96.2% ± 5.4% | 0.294 |
| 3-Backbone Fusion (LogReg) | 97.4% ± 2.4% | 97.1% ± 2.7% | 0.277 |
| **3-Backbone Fusion (Soft Ensemble)** | **97.7% ± 2.3%** | **97.3% ± 2.6%** | **0.311** |

Aggregated out-of-fold accuracy: **97.84%** (**3 / 139** misclassified, all with low confidence between 34.7% and 46.3%).

## Usage

### 1. Predict via CLI

```powershell
# Single image
python predict.py "path/to/soil_image.jpg"

# Multiple images or an entire folder
python predict.py img1.png img2.jpg "path/to/folder"

# JSON output (top 6 classes)
python predict.py "path/to/soil_image.jpg" --top-k 6 --json
```

### 2. Predict via Web UI

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in your browser, upload a soil photo, and click **Classify Soil**.

### 3. Retrain

```powershell
python train.py --data-dir "Soil Types" --tta tta4 --n-splits 5 --n-repeats 5
```

## Caveats & Next Steps

- This dataset is small (139 unique images; only 9 unique `Alluvial soil` images), so real-world photos taken under very different lighting, wet/dry states, or containing heavy background clutter (hands, grass, sky, pots) may produce lower confidence or errors.
- Adding more diverse field photos — especially for `Alluvial soil` and `Loamy soil` — and retraining with `python train.py` will improve generalization further.
- The model flags predictions below **45%** confidence with a warning to review the top candidates.
