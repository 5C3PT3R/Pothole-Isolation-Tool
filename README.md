# Pothole Isolation Tool

Road damage detection + severity classification system. Combines a **YOLOv8m** detector (trained on [RDD2022 India](https://github.com/sekilab/RoadDamageDetector)) with a **fastai ResNet34** severity classifier. Includes a Streamlit web frontend for end-to-end inference.

## Pipeline

```
Image Upload
    ↓
YOLOv8m Detector  →  Bounding boxes for 5 damage types
    ↓
For each "Pothole" detection:
    ↓
Crop region → Severity Classifier (S/A/B/C)
    ↓
Annotated image + severity table
```

## Classes

| ID | Class | Description |
|----|-------|-------------|
| 0 | Longitudinal Crack | Cracks parallel to the road direction |
| 1 | Transverse Crack | Cracks perpendicular to the road direction |
| 2 | Alligator Crack | Interconnected cracks forming a pattern |
| 3 | Other Corruption | Surface deterioration, repairs, block cracks |
| 4 | Pothole | Holes in the road surface |

## Model Performance

Trained on **3216 images**, validated on **568 images** (85/15 split).

| Metric | Score |
|--------|-------|
| mAP50 | 0.444 |
| mAP50-95 | 0.184 |

**Per-class AP50:**

| Class | AP50 |
|-------|------|
| Longitudinal Crack | 0.344 |
| Transverse Crack | 0.229 |
| Alligator Crack | 0.621 |
| Other Corruption | 0.607 |
| Pothole | 0.418 |

### Training Curves

![Training Results](samples/training_results/results.png)

### Confusion Matrix

![Confusion Matrix](samples/training_results/confusion_matrix.png)

### Precision-Recall Curve

![PR Curve](samples/training_results/BoxPR_curve.png)

## Sample Predictions

| Test Image | Model Prediction |
|------------|-----------------|
| ![](samples/test_images/20250223_144934.jpg) | ![](samples/predictions/20250223_144934.jpg) |
| ![](samples/test_images/vlcsnap-00184.jpg) | ![](samples/predictions/vlcsnap-00184.jpg) |
| ![](samples/test_images/vlcsnap-2025-02-19-14h05m11s136.jpg) | ![](samples/predictions/vlcsnap-2025-02-19-14h05m11s136.jpg) |

## Setup

### Requirements
- Python 3.11+
- NVIDIA GPU with CUDA support (recommended)
- ~2 GB disk space for dataset + model

### Installation

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics
```

### Usage

Run the notebook `road_damage_india.ipynb` step by step:

1. **Step 1** - Install dependencies and verify GPU
2. **Step 2** - Download RDD2022 India dataset (~502 MB)
3. **Step 3** - Inspect raw class distribution
4. **Step 4** - Convert VOC XML annotations to YOLO format with 85/15 train/val split
5. **Step 5** - Create YAML config
6. **Step 6** - Visual verification of bounding boxes
7. **Step 7** - Train YOLOv8m (auto-detects GPU/CPU)
8. **Step 8** - Evaluate model (mAP metrics)
9. **Step 9** - View training plots
10. **Step 10** - Run inference on validation images
11. **Step 11** - Predict on your own images
12. **Step 12** - Export model to ONNX

### Quick Inference

```python
from ultralytics import YOLO

model = YOLO('path/to/best.pt')
results = model.predict(source='path/to/images', conf=0.25, save=True)
```

## Web Frontend (Streamlit)

The `app/` folder contains an integrated web app that runs both the YOLO detector and the severity classifier on uploaded images.

### Setup

```bash
cd app
pip install -r requirements.txt
```

Place the trained models:
- YOLO weights are loaded automatically from `runs/detect/runs/road_damage_india/weights/best.pt`
- Drop `Severity_classifier.pkl` into `app/models/`. To train it yourself, run `train_severity.ipynb` (downloads the Kaggle severity dataset and trains a ResNet34 in ~2 min on a modern GPU). The severity step is skipped automatically if the file is missing.

### Run

```bash
streamlit run app/app.py
```

The app provides:
- Image upload and adjustable confidence threshold
- Annotated image with bounding boxes for all damage types
- Per-pothole severity rating (Severe / High / Moderate / Minor)
- Per-detection table and a downloadable annotated result

### Severity Classifier

| Class | Severity | Color |
|-------|----------|-------|
| `major_pothole` | Major | Red |
| `medium_pothole` | Medium | Orange |
| `minor_pothole` | Minor | Green |

Trained with fastai + ResNet34 on the [Annotated Potholes with Severity Levels](https://www.kaggle.com/datasets/idanbaru/annotated-potholes-with-severity-levels) dataset. The pipeline crops each YOLO-detected pothole bbox, resizes to 224×224, and runs the ResNet34 classifier.

**Severity model performance (8 epochs fine-tuning, 224 px crops):**

| Metric | Score |
|--------|-------|
| Accuracy | 0.723 |
| Macro F1 | 0.729 |
| Macro Precision | 0.735 |
| Macro Recall | 0.725 |

Training notebook: `train_severity.ipynb`. Model is too large for git (87 MB) — see [Releases](https://github.com/5C3PT3R/Pothole-Isolation-Tool/releases) for the trained `.pkl`, or run the notebook to train your own.

## Dataset

- **Source**: [RDD2022 - Road Damage Dataset](https://github.com/sekilab/RoadDamageDetector)
- **Subset**: India only (7706 images, 3784 with valid annotations)
- **Format**: Pascal VOC XML converted to YOLO format
- **Class mapping**: D00/D01 -> Longitudinal, D10/D11 -> Transverse, D20 -> Alligator, D43/D44/D50/Repair/Block crack -> Other, D40 -> Pothole

## Tech Stack

- **Model**: YOLOv8m (Ultralytics)
- **Framework**: PyTorch 2.5.1 + CUDA 12.1
- **Training**: AdamW optimizer, cosine LR schedule, mosaic + mixup augmentation
- **Hardware**: NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)
