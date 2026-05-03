"""
Pothole Isolation Tool — Integrated Frontend
Combines YOLOv8 detection (5 road damage classes) with fastai severity classifier.
"""

import io
import platform
import pathlib
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# Windows fastai path fix
if platform.system() == 'Windows':
    pathlib.PosixPath = pathlib.WindowsPath


# Paths
APP_DIR = Path(__file__).parent
MODELS_DIR = APP_DIR / 'models'
YOLO_WEIGHTS = APP_DIR.parent / 'runs' / 'detect' / 'runs' / 'road_damage_india' / 'weights' / 'best.pt'
SEVERITY_PKL = MODELS_DIR / 'Severity_classifier.pkl'

# Detection classes
CLASS_NAMES = ['Longitudinal Crack', 'Transverse Crack', 'Alligator Crack',
               'Other Corruption', 'Pothole']
CLASS_COLORS = [(231, 76, 60), (52, 152, 219), (155, 89, 182),
                (241, 196, 15), (46, 204, 113)]
POTHOLE_CLASS_ID = 4

# Severity mapping — supports both the bbox-trained 3-class model
# (minor/medium/major) and the older S/A/B/C label scheme.
SEVERITY_MAP = {
    'major_pothole': ('Major', '#c0392b'),
    'medium_pothole': ('Medium', '#e67e22'),
    'minor_pothole': ('Minor', '#27ae60'),
    'S': ('Severe', '#c0392b'),
    'A': ('High', '#e67e22'),
    'B': ('Moderate', '#f1c40f'),
    'C': ('Minor', '#27ae60'),
}
SEVERITY_ORDER = ['major_pothole', 'medium_pothole', 'minor_pothole', 'S', 'A', 'B', 'C']


# ---------- Model loading (cached) ----------

@st.cache_resource
def load_yolo():
    from ultralytics import YOLO
    if not YOLO_WEIGHTS.exists():
        return None
    return YOLO(str(YOLO_WEIGHTS))


@st.cache_resource
def load_severity():
    if not SEVERITY_PKL.exists():
        return None
    from fastai.vision.all import load_learner
    return load_learner(str(SEVERITY_PKL))


# ---------- Inference ----------

def detect(model, pil_img, conf):
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    results = model.predict(img_bgr, conf=conf, verbose=False)[0]
    detections = []
    for box in results.boxes:
        cls = int(box.cls[0])
        conf_val = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        detections.append({'class_id': cls, 'class_name': CLASS_NAMES[cls],
                           'conf': conf_val, 'bbox': (x1, y1, x2, y2)})
    return detections


def classify_severity(model, pil_crop):
    from fastai.vision.all import PILImage
    fastai_img = PILImage.create(np.array(pil_crop))
    pred, pred_idx, probs = model.predict(fastai_img)
    return str(pred), float(probs[pred_idx])


def draw_detections(pil_img, detections, severities=None):
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    for i, d in enumerate(detections):
        x1, y1, x2, y2 = d['bbox']
        color = CLASS_COLORS[d['class_id']]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        label = f"{d['class_name']} {d['conf']:.2f}"
        if severities and i in severities:
            sev_code, _ = severities[i]
            sev_text = SEVERITY_MAP.get(sev_code, (sev_code, '#888'))[0]
            label = f"{sev_text} Pothole"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------- UI ----------

st.set_page_config(page_title="Pothole Isolation Tool", page_icon="🛣", layout="wide")

st.title("Pothole Isolation Tool")
st.caption("Road damage detection + severity classification")

# Sidebar
with st.sidebar:
    st.header("Settings")
    conf_threshold = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
    run_severity = st.checkbox("Run severity on potholes", value=True)
    st.divider()
    st.subheader("Model status")
    yolo_model = load_yolo()
    sev_model = load_severity()
    st.write("YOLO detector:", "Loaded" if yolo_model else "Not found")
    st.write("Severity classifier:", "Loaded" if sev_model else "Not found")
    if not yolo_model:
        st.error(f"Missing: `{YOLO_WEIGHTS}`")
    if not sev_model:
        st.warning(f"Missing: `{SEVERITY_PKL}`. Drop the .pkl file there to enable severity.")

# Main upload
uploaded = st.file_uploader("Upload a road image", type=['jpg', 'jpeg', 'png'])

if uploaded is None:
    st.info("Upload an image to begin. The detector will find road damage; potholes also get a severity rating.")
    st.stop()

if yolo_model is None:
    st.error("YOLO weights not found. Train the model or check the path.")
    st.stop()

pil_img = Image.open(uploaded).convert('RGB')

with st.spinner("Detecting road damage..."):
    detections = detect(yolo_model, pil_img, conf_threshold)

# Run severity on potholes
severities = {}
if run_severity and sev_model is not None:
    with st.spinner("Classifying pothole severity..."):
        for i, d in enumerate(detections):
            if d['class_id'] == POTHOLE_CLASS_ID:
                x1, y1, x2, y2 = d['bbox']
                crop = pil_img.crop((x1, y1, x2, y2))
                if crop.size[0] >= 10 and crop.size[1] >= 10:
                    sev_code, sev_conf = classify_severity(sev_model, crop)
                    severities[i] = (sev_code, sev_conf)

annotated = draw_detections(pil_img, detections, severities)

# Layout
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("Detection Result")
    st.image(annotated, use_container_width=True)

with col2:
    st.subheader("Summary")
    if not detections:
        st.warning("No road damage detected. Try lowering the confidence threshold.")
    else:
        # Counts per class
        class_counts = {}
        for d in detections:
            class_counts[d['class_name']] = class_counts.get(d['class_name'], 0) + 1
        st.write("**Damage detected:**")
        for cls, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            st.write(f"- {cls}: **{count}**")

    # Pothole severity breakdown
    if severities:
        st.divider()
        st.subheader("Pothole Severity")
        sev_counts = {}
        for sev_code, _ in severities.values():
            sev_counts[sev_code] = sev_counts.get(sev_code, 0) + 1
        for code in SEVERITY_ORDER:
            if code in sev_counts:
                label, color = SEVERITY_MAP[code]
                st.markdown(
                    f"<div style='padding:8px;background:{color};color:white;border-radius:4px;margin-bottom:4px;'>"
                    f"{label}: <b>{sev_counts[code]}</b></div>",
                    unsafe_allow_html=True,
                )

# Per-detection table
if detections:
    st.divider()
    st.subheader("Per-detection details")
    rows = []
    for i, d in enumerate(detections):
        sev = '—'
        if i in severities:
            sev_code, sev_conf = severities[i]
            sev_label = SEVERITY_MAP.get(sev_code, (sev_code, ''))[0]
            sev = f"{sev_label} ({sev_conf:.2f})"
        rows.append({
            'ID': i + 1,
            'Damage Type': d['class_name'],
            'Confidence': f"{d['conf']:.2f}",
            'Severity': sev,
            'BBox (x1,y1,x2,y2)': str(d['bbox']),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

# Download annotated
buf = io.BytesIO()
Image.fromarray(annotated).save(buf, format='JPEG')
st.download_button("Download annotated image", buf.getvalue(),
                   file_name=f"annotated_{uploaded.name}", mime="image/jpeg")
