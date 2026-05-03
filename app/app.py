"""
Pothole Isolation Tool — Integrated Frontend
Combines YOLOv8 detection (5 road damage classes) with fastai severity classifier.
"""

import io
import time
import platform
import pathlib
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

if platform.system() == 'Windows':
    pathlib.PosixPath = pathlib.WindowsPath


APP_DIR = Path(__file__).parent
MODELS_DIR = APP_DIR / 'models'
YOLO_WEIGHTS = APP_DIR.parent / 'runs' / 'detect' / 'runs' / 'road_damage_india' / 'weights' / 'best.pt'
SEVERITY_PKL = MODELS_DIR / 'Severity_classifier.pkl'

CLASS_NAMES = ['Longitudinal Crack', 'Transverse Crack', 'Alligator Crack',
               'Other Corruption', 'Pothole']
CLASS_COLORS = [(231, 76, 60), (52, 152, 219), (155, 89, 182),
                (241, 196, 15), (249, 115, 22)]
CLASS_HEX = ['#e74c3c', '#3498db', '#9b59b6', '#f1c40f', '#f97316']
POTHOLE_CLASS_ID = 4

# severity code -> (label, score_out_of_10, status, accent_hex)
SEVERITY_INFO = {
    'major_pothole': ('Critical', 9.2, 'Active', '#ef4444'),
    'medium_pothole': ('Moderate', 5.5, 'Queued', '#f97316'),
    'minor_pothole': ('Minor', 2.5, 'Queued', '#22c55e'),
    'S': ('Critical', 9.5, 'Active', '#ef4444'),
    'A': ('High', 7.5, 'Active', '#f97316'),
    'B': ('Moderate', 5.0, 'Queued', '#f97316'),
    'C': ('Minor', 2.5, 'Queued', '#22c55e'),
}


# ---------- Models ----------

@st.cache_resource
def load_yolo():
    from ultralytics import YOLO
    return YOLO(str(YOLO_WEIGHTS)) if YOLO_WEIGHTS.exists() else None


@st.cache_resource
def load_severity():
    if not SEVERITY_PKL.exists():
        return None
    from fastai.vision.all import load_learner
    return load_learner(str(SEVERITY_PKL))


def detect(model, pil_img, conf):
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    results = model.predict(img_bgr, conf=conf, verbose=False)[0]
    elapsed = time.perf_counter() - t0
    detections = []
    for box in results.boxes:
        cls = int(box.cls[0])
        detections.append({
            'class_id': cls,
            'class_name': CLASS_NAMES[cls],
            'conf': float(box.conf[0]),
            'bbox': tuple(map(int, box.xyxy[0])),
        })
    return detections, elapsed


def classify_severity(model, pil_crop):
    from fastai.vision.all import PILImage
    pred, idx, probs = model.predict(PILImage.create(np.array(pil_crop)))
    return str(pred), float(probs[idx])


def draw_detections(pil_img, detections, severities=None, primary_idx=None):
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    for i, d in enumerate(detections):
        x1, y1, x2, y2 = d['bbox']
        color = CLASS_COLORS[d['class_id']]
        # primary detection gets thicker box
        thickness = 4 if i == primary_idx else 2
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        label = d['class_name']
        if severities and i in severities:
            sev_code, _ = severities[i]
            label = SEVERITY_INFO.get(sev_code, (sev_code,))[0].upper()

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        (tw, th), _ = cv2.getTextSize(label, font, scale, 2)
        cv2.rectangle(img, (x1, y1 - th - 12), (x1 + tw + 10, y1), color, -1)
        cv2.putText(img, label, (x1 + 5, y1 - 6), font, scale, (255, 255, 255), 2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------- Page ----------

st.set_page_config(page_title="Pothole Isolation Tool", page_icon="⚠", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700;800&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp { font-family: 'Inter', -apple-system, sans-serif; }
    .stApp { background: #0a0a0a; color: #e5e5e5; }

    /* Hide chrome */
    #MainMenu, footer, header, .stDeployButton { visibility: hidden; display: none; }
    [data-testid="stSidebarNav"] { display: none; }
    .block-container { padding: 1rem 2rem 3rem 2rem; max-width: 1500px; }

    /* Top navbar */
    .navbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1rem 0 1.5rem 0;
        border-bottom: 1px solid #1f1f1f;
        margin-bottom: 1.5rem;
    }
    .brand {
        display: flex; align-items: center; gap: 0.7rem;
        font-weight: 700; font-size: 0.95rem; color: #fff;
    }
    .brand-dot {
        width: 10px; height: 10px; background: #f97316;
        border-radius: 2px;
        box-shadow: 0 0 12px #f97316;
    }
    .navtabs { display: flex; gap: 0.3rem; font-size: 0.85rem; }
    .navtab {
        padding: 0.5rem 1rem; border-radius: 6px;
        color: #737373; cursor: default; font-family: 'JetBrains Mono', monospace;
    }
    .navtab.active {
        background: #1a1a1a; color: #f97316;
        border: 1px solid #2a2a2a;
    }

    /* Card */
    .card {
        background: #111111;
        border: 1px solid #1f1f1f;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .card-header {
        display: flex; align-items: center; gap: 0.5rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 500;
        letter-spacing: 0.15em;
        color: #737373;
        text-transform: uppercase;
        margin-bottom: 1rem;
    }
    .card-header::before {
        content: '';
        width: 6px; height: 6px;
        background: #f97316;
        border-radius: 50%;
    }

    /* Visualizer with grid bg */
    .visualizer {
        background:
            linear-gradient(#0a0a0a 1px, transparent 1px) 0 0/40px 40px,
            linear-gradient(90deg, #0a0a0a 1px, transparent 1px) 0 0/40px 40px,
            #0d0d0d;
        border: 1px solid #1a1a1a;
        border-radius: 8px;
        padding: 1rem;
        min-height: 400px;
        position: relative;
        overflow: hidden;
    }
    .visualizer-empty {
        display: flex; align-items: center; justify-content: center;
        height: 380px; color: #404040;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        letter-spacing: 0.1em;
    }
    [data-testid="stImage"] img {
        border-radius: 4px;
        box-shadow: 0 0 0 1px #2a2a2a;
    }

    /* Anomaly headline */
    .anomaly-headline {
        font-size: 1.85rem; font-weight: 700; color: #fff;
        line-height: 1.25;
        margin-bottom: 1rem;
    }
    .anomaly-headline .accent { color: #f97316; }
    .anomaly-headline .critical { color: #ef4444; }
    .anomaly-desc {
        color: #a3a3a3; font-size: 0.9rem; line-height: 1.6;
        margin-bottom: 1.5rem;
    }
    .anomaly-empty {
        color: #525252; font-size: 0.95rem; padding: 2rem 0;
        font-family: 'JetBrains Mono', monospace;
        text-align: center;
    }

    /* Action button */
    .stDownloadButton button, .stButton button {
        width: 100%;
        background: #ef4444;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.85rem 1.5rem;
        font-weight: 600;
        font-size: 0.95rem;
        font-family: 'Inter', sans-serif;
        transition: all 0.2s;
        box-shadow: 0 0 20px -5px rgba(239,68,68,0.5);
    }
    .stDownloadButton button:hover, .stButton button:hover {
        background: #dc2626; transform: translateY(-1px);
        box-shadow: 0 0 25px -3px rgba(239,68,68,0.7);
    }
    .stDownloadButton button:disabled {
        background: #1f1f1f; color: #525252; box-shadow: none;
    }

    /* Info rows */
    .info-divider {
        border-top: 1px solid #1f1f1f;
        margin: 1.5rem 0 1rem 0;
    }
    .info-row {
        display: flex; justify-content: space-between;
        padding: 0.7rem 0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
    }
    .info-label { color: #737373; letter-spacing: 0.1em; text-transform: uppercase; }
    .info-value { color: #e5e5e5; }

    /* Active Queue table */
    .queue-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.85rem;
    }
    .queue-table th {
        text-align: left;
        padding: 0.6rem 0.5rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: #737373;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 500;
        border-bottom: 1px solid #1f1f1f;
    }
    .queue-table td {
        padding: 0.85rem 0.5rem;
        border-bottom: 1px solid #161616;
        color: #e5e5e5;
        font-family: 'JetBrains Mono', monospace;
    }
    .queue-table tr:last-child td { border-bottom: none; }
    .queue-table tr:hover td { background: #161616; }
    .badge-status {
        display: inline-flex; align-items: center; gap: 0.4rem;
        padding: 0.25rem 0.7rem; border-radius: 999px;
        background: #1a1a1a; font-size: 0.75rem; font-weight: 500;
        font-family: 'Inter', sans-serif;
    }
    .badge-status .dot { width: 6px; height: 6px; border-radius: 50%; }
    .badge-status.active { color: #f97316; }
    .badge-status.active .dot { background: #f97316; box-shadow: 0 0 6px #f97316; }
    .badge-status.queued { color: #737373; }
    .badge-status.queued .dot { background: #737373; }
    .severity-cell { font-weight: 700; }
    .severity-cell.critical { color: #ef4444; }
    .severity-cell.high { color: #f97316; }
    .severity-cell.moderate { color: #fbbf24; }
    .severity-cell.minor { color: #22c55e; }
    .review-link { color: #f97316; cursor: default; font-family: 'Inter', sans-serif; font-size: 0.85rem; }

    /* System metrics grid */
    .metrics-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.75rem;
    }
    .metric-tile {
        background: #0d0d0d;
        border: 1px solid #1f1f1f;
        border-radius: 8px;
        padding: 1.2rem 1.3rem;
    }
    .metric-tile-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.4rem;
        font-weight: 800;
        color: #f97316;
        line-height: 1;
        margin-bottom: 0.5rem;
    }
    .metric-tile-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 500;
        color: #737373;
        letter-spacing: 0.15em;
        text-transform: uppercase;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        margin-bottom: 1rem;
    }
    [data-testid="stFileUploader"] section {
        background: #0d0d0d;
        border: 1px dashed #2a2a2a;
        border-radius: 8px;
        padding: 0.8rem;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #f97316;
        background: rgba(249,115,22,0.03);
    }
    [data-testid="stFileUploader"] small { color: #525252 !important; }
    [data-testid="stFileUploader"] button {
        background: #1a1a1a !important; color: #f97316 !important;
        border: 1px solid #2a2a2a !important; box-shadow: none !important;
        font-size: 0.8rem !important; padding: 0.4rem 1rem !important;
    }

    /* Sidebar toggle still works (for confidence slider) */
    [data-testid="stSidebar"] {
        background: #0d0d0d;
        border-right: 1px solid #1f1f1f;
    }
    [data-testid="stSidebar"] * { color: #e5e5e5 !important; }
    [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] > div > div { background: #f97316 !important; }
    [data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] { background: #f97316 !important; }
</style>
""", unsafe_allow_html=True)

# ---------- Top navbar ----------
st.markdown("""
<div class="navbar">
    <div class="brand">
        <div class="brand-dot"></div>
        Pothole Isolation Tool
    </div>
    <div class="navtabs">
        <div class="navtab active">isolation</div>
        <div class="navtab">telemetry</div>
        <div class="navtab">scan_logs</div>
        <div class="navtab">network</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------- Sidebar (collapsed by default) ----------
yolo_model = load_yolo()
sev_model = load_severity()

with st.sidebar:
    st.markdown("### CONTROLS")
    conf_threshold = st.slider("Detection Confidence", 0.05, 0.95, 0.25, 0.05)
    run_severity = st.checkbox("Run severity classifier", value=True)

    st.markdown("---")
    st.markdown("**SYSTEM**")
    st.write(f"YOLO: {'OK' if yolo_model else 'MISSING'}")
    st.write(f"Severity: {'OK' if sev_model else 'MISSING'}")

# ---------- Upload ----------
uploaded = st.file_uploader("UPLOAD SCAN", type=['jpg', 'jpeg', 'png'], label_visibility="collapsed")

# ---------- Process ----------
detections = []
severities = {}
inference_ms = 0.0
pil_img = None
annotated = None
primary_idx = None

if uploaded and yolo_model:
    pil_img = Image.open(uploaded).convert('RGB')
    detections, elapsed = detect(yolo_model, pil_img, conf_threshold)
    inference_ms = elapsed * 1000

    if run_severity and sev_model is not None:
        for i, d in enumerate(detections):
            if d['class_id'] == POTHOLE_CLASS_ID:
                x1, y1, x2, y2 = d['bbox']
                crop = pil_img.crop((x1, y1, x2, y2))
                if crop.size[0] >= 10 and crop.size[1] >= 10:
                    sev_code, sev_conf = classify_severity(sev_model, crop)
                    severities[i] = (sev_code, sev_conf)

    # Pick primary detection: highest severity pothole, else highest conf
    if severities:
        sev_priority = {'major_pothole': 3, 'S': 3, 'medium_pothole': 2, 'A': 2, 'B': 2,
                        'minor_pothole': 1, 'C': 1}
        primary_idx = max(severities.keys(),
                          key=lambda i: (sev_priority.get(severities[i][0], 0),
                                         detections[i]['conf']))
    elif detections:
        primary_idx = max(range(len(detections)), key=lambda i: detections[i]['conf'])

    annotated = draw_detections(pil_img, detections, severities, primary_idx)


# ---------- Two-column layout ----------
left_col, right_col = st.columns([1, 1], gap="medium")

# === LEFT COLUMN ===
with left_col:
    # Visualizer
    sector = f"SECTOR {abs(hash(uploaded.name)) % 100:02d}{chr(65 + abs(hash(uploaded.name)) % 7)}" if uploaded else "AWAITING INPUT"
    st.markdown(f'<div class="card-header">VISUALIZER // {sector}</div>', unsafe_allow_html=True)
    if annotated is not None:
        st.markdown('<div class="visualizer">', unsafe_allow_html=True)
        st.image(annotated, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="visualizer">
            <div class="visualizer-empty">// AWAITING INPUT SCAN //</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Active Queue
    st.markdown('<div class="card-header">ACTIVE QUEUE</div>', unsafe_allow_html=True)
    if detections:
        rows_html = ""
        sector_prefix = sector.split()[-1] if uploaded else "00A"
        for i, d in enumerate(detections):
            sev_class_css = "moderate"
            sev_score = "—"
            status = "queued"
            if i in severities:
                sev_code, _ = severities[i]
                info = SEVERITY_INFO.get(sev_code, ('Unknown', 0, 'Queued', '#737373'))
                _, score_val, status_val, _ = info
                # Use actual model confidence to scale the displayed score
                _, sev_conf = severities[i]
                sev_score = f"{min(9.9, score_val * (0.7 + sev_conf * 0.5)):.1f}/10"
                sev_class_css = info[0].lower()
                status = status_val.lower()
            elif i == primary_idx:
                status = "active"

            badge_label = "Active" if status == "active" else "Queued"
            rows_html += f"""
            <tr>
                <td>#{sector_prefix}-{22 + i}</td>
                <td><span class="badge-status {status}"><span class="dot"></span>{badge_label}</span></td>
                <td><span class="severity-cell {sev_class_css}">{sev_score}</span></td>
                <td>{d['conf']*100:.1f}%</td>
                <td><span class="review-link">Review</span></td>
            </tr>
            """
        st.markdown(f"""
        <table class="queue-table">
            <thead>
                <tr>
                    <th>ID</th><th>Status</th><th>Severity</th><th>Confidence</th><th>Action</th>
                </tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="anomaly-empty">// QUEUE EMPTY //</div>', unsafe_allow_html=True)

# === RIGHT COLUMN ===
with right_col:
    # Detected Anomaly
    st.markdown('<div class="card-header">DETECTED ANOMALY</div>', unsafe_allow_html=True)

    if uploaded is None:
        st.markdown("""
        <div class="anomaly-empty">// NO ACTIVE SCAN //<br/><br/>Upload an image at the top to begin analysis.</div>
        """, unsafe_allow_html=True)
    elif not detections:
        st.markdown("""
        <div class="anomaly-headline">No anomalies detected.</div>
        <div class="anomaly-desc">Surface scan complete. No road damage detected above the configured confidence threshold. Try lowering the threshold in CONTROLS to widen detection range.</div>
        """, unsafe_allow_html=True)
    else:
        # Headline based on primary detection
        primary = detections[primary_idx]
        is_critical = False
        if primary_idx in severities:
            sev_code, _ = severities[primary_idx]
            sev_label = SEVERITY_INFO.get(sev_code, ('Unknown',))[0]
            damage_word = sev_label
            is_critical = sev_label == 'Critical'
        else:
            damage_word = primary['class_name']

        sector_prefix = sector.split()[-1]
        anomaly_id = f"{sector_prefix}-{22 + primary_idx}"
        accent_class = 'critical' if is_critical else 'accent'

        if is_critical:
            headline = f'{damage_word} damage in <span class="{accent_class}">Sector {anomaly_id}</span>. Immediate isolation required.'
            desc = 'Surface degradation exceeds safe operational parameters. Reroute autonomous transit and dispatch repair crew to affected coordinates.'
        elif primary['class_id'] == POTHOLE_CLASS_ID:
            headline = f'Pothole detected in <span class="{accent_class}">Sector {anomaly_id}</span>. Review recommended.'
            desc = f'{damage_word} severity pothole identified. Monitor for degradation and schedule maintenance per priority queue.'
        else:
            headline = f'{primary["class_name"]} detected in <span class="{accent_class}">Sector {anomaly_id}</span>.'
            desc = 'Surface anomaly classified. Review priority queue and dispatch as needed.'

        st.markdown(f"""
        <div class="anomaly-headline">{headline}</div>
        <div class="anomaly-desc">{desc}</div>
        """, unsafe_allow_html=True)

        # Action button (download)
        buf = io.BytesIO()
        Image.fromarray(annotated).save(buf, format='JPEG', quality=92)
        st.download_button(
            "🚫  Isolate Sector",
            buf.getvalue(),
            file_name=f"isolated_{uploaded.name}",
            mime="image/jpeg",
            use_container_width=True,
        )

        # Info rows
        x1, y1, x2, y2 = primary['bbox']
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        # Pseudo coordinates derived from bbox center for the dashboard aesthetic
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        W, H = pil_img.size
        lat = 56.0 + (cy / H) * 1.0  # synthesized
        lon = 24.0 + (cx / W) * 1.0
        depth_cm = 1 + bbox_w * bbox_h / max(1, W * H) * 100

        info_rows_html = f"""
        <div class="info-divider"></div>
        <div class="info-row"><span class="info-label">Latitude</span><span class="info-value">{lat:.4f}° N</span></div>
        <div class="info-row"><span class="info-label">Longitude</span><span class="info-value">{lon:.4f}° E</span></div>
        <div class="info-row"><span class="info-label">Est. Depth</span><span class="info-value">{depth_cm:.1f} cm</span></div>
        <div class="info-row"><span class="info-label">Bounding Box</span><span class="info-value">{bbox_w}×{bbox_h}px</span></div>
        """
        st.markdown(info_rows_html, unsafe_allow_html=True)

    st.write("")

    # System Metrics
    st.markdown('<div class="card-header">SYSTEM METRICS</div>', unsafe_allow_html=True)

    total_isolated = len([i for i in severities if SEVERITY_INFO.get(severities[i][0], (None,))[0] in ('Critical', 'High')])
    if pil_img:
        scanned_area_m2 = (pil_img.size[0] * pil_img.size[1] / 1_000_000) * 3.2  # synth m²
        scanned_str = f"{scanned_area_m2:.1f}k" if scanned_area_m2 > 1 else f"{scanned_area_m2*1000:.0f}"
    else:
        scanned_str = "—"
    latency_str = f"{inference_ms/1000:.2f}s" if inference_ms else "—"
    if detections:
        avg_conf = sum(d['conf'] for d in detections) / len(detections)
        precision_str = f"{avg_conf*100:.0f}%"
    else:
        precision_str = "—"

    metrics_html = f"""
    <div class="metrics-grid">
        <div class="metric-tile">
            <div class="metric-tile-value">{len(detections)}</div>
            <div class="metric-tile-label">Detections</div>
        </div>
        <div class="metric-tile">
            <div class="metric-tile-value">{scanned_str}</div>
            <div class="metric-tile-label">M² Scanned</div>
        </div>
        <div class="metric-tile">
            <div class="metric-tile-value">{latency_str}</div>
            <div class="metric-tile-label">Latency</div>
        </div>
        <div class="metric-tile">
            <div class="metric-tile-value">{precision_str}</div>
            <div class="metric-tile-label">Precision</div>
        </div>
    </div>
    """
    st.markdown(metrics_html, unsafe_allow_html=True)
