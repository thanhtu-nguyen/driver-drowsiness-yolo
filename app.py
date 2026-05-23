"""
DrowsGuard — HUD Edition
Streamlit app · Futuristic/HUD theme
Modes: Webcam real-time | Video upload
"""

import tempfile
import time
from collections import deque
from pathlib import Path

import cv2
import requests
import streamlit as st

from src.config import DrowsinessConfig
from src.detector import YOLODrowsinessDetector
from src.drowsiness_logic import DrowsinessLogic

# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DrowsGuard · HUD",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CSS — Deep HUD aesthetic
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Share+Tech+Mono&display=swap');

:root {
    --bg:          #03080f;
    --panel:       #060f1c;
    --panel2:      #071523;
    --border:      #0d3352;
    --border-glow: #0a5a8a;
    --cyan:        #00d4ff;
    --cyan-dim:    #005f7a;
    --green:       #0fff7a;
    --amber:       #ffb400;
    --red:         #ff2d55;
    --text:        #a8d4ec;
    --dim:         #2d6080;
    --glow-c:      0 0 20px #00d4ff55;
    --glow-g:      0 0 20px #0fff7a55;
    --glow-r:      0 0 20px #ff2d5555;
}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
}
[data-testid="stSidebar"] {
    background: var(--panel) !important;
    border-right: 1px solid var(--border) !important;
}
* { font-family: 'Share Tech Mono', monospace; }
h1,h2,h3,h4,h5 { font-family: 'Orbitron', sans-serif !important; }

/* Grid background */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed; inset: 0; z-index: 0; pointer-events: none;
    background-image:
        linear-gradient(rgba(0,180,255,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,180,255,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
}

/* Sidebar labels */
[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--cyan) !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.2em;
    margin-bottom: 0.3rem;
    text-shadow: var(--glow-c);
}
[data-testid="stSidebar"] hr { border-color: var(--border) !important; margin: 1rem 0; }

/* Buttons */
.stButton > button {
    background: transparent !important;
    border: 1px solid var(--cyan) !important;
    color: var(--cyan) !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.12em;
    padding: 0.4rem 1rem;
    transition: all 0.15s ease;
    border-radius: 2px !important;
}
.stButton > button:hover {
    background: var(--cyan) !important;
    color: var(--bg) !important;
    box-shadow: var(--glow-c);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: var(--panel2) !important;
    border: 1px dashed var(--border-glow) !important;
    border-radius: 3px !important;
}

/* Image */
[data-testid="stImage"] img {
    border: 1px solid var(--border-glow);
    box-shadow: 0 0 30px #00d4ff18;
    border-radius: 2px;
}

/* Progress */
.stProgress > div > div {
    background: linear-gradient(90deg, var(--cyan), var(--green)) !important;
    box-shadow: var(--glow-c);
}

/* Metrics */
[data-testid="metric-container"] {
    background: var(--panel2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 3px !important;
    padding: 0.8rem 1rem !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Orbitron', sans-serif !important;
    color: var(--cyan) !important;
    text-shadow: var(--glow-c);
}
[data-testid="stMetricLabel"] { color: var(--dim) !important; font-size: 0.65rem !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.15em;
    color: var(--dim) !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    border-bottom: none !important;
    padding: 0.5rem 1.2rem !important;
    border-radius: 3px 3px 0 0 !important;
}
.stTabs [aria-selected="true"] {
    color: var(--cyan) !important;
    border-color: var(--border-glow) !important;
    background: var(--panel2) !important;
    text-shadow: var(--glow-c);
}

/* Scrollbar */
::-webkit-scrollbar { width: 4px; background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

/* Danger pulse */
@keyframes danger-pulse {
    0%,100% { opacity:1; box-shadow: 0 0 20px #ff2d5588; }
    50%      { opacity:0.5; box-shadow: 0 0 4px #ff2d5522; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex;align-items:baseline;gap:16px;padding:0.5rem 0 0.2rem">
    <span style="font-family:'Orbitron',sans-serif;font-size:2rem;font-weight:900;
                 color:#00d4ff;text-shadow:0 0 24px #00d4ff80;letter-spacing:0.1em">
        ◈ DROWSGUARD
    </span>
    <span style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;
                 color:#2d6080;border:1px solid #0d3352;padding:0.2rem 0.6rem;
                 border-radius:2px;letter-spacing:0.1em">
        DRIVER MONITORING SYSTEM · v2.1
    </span>
</div>
<div style="height:1px;background:linear-gradient(90deg,#00d4ff44,#0d3352,transparent);
            margin-bottom:1.2rem"></div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
_STYLE = {
    "OK":      {"color": "#0fff7a", "shadow": "0 0 18px #0fff7a66", "icon": "■", "anim": ""},
    "WARNING": {"color": "#ffb400", "shadow": "0 0 18px #ffb40066", "icon": "▲", "anim": ""},
    "DANGER":  {"color": "#ff2d55", "shadow": "0 0 18px #ff2d5566", "icon": "●",
                "anim": "animation:danger-pulse 0.6s infinite;"},
}


def render_status(status: str, reason: str = "") -> str:
    s = _STYLE.get(status, _STYLE["OK"])
    badge = (
        f'<div style="display:inline-flex;align-items:center;gap:10px;'
        f'border:1px solid {s["color"]};padding:0.45rem 1.2rem;border-radius:3px;'
        f'box-shadow:{s["shadow"]};{s["anim"]}">'
        f'<span style="color:{s["color"]};font-family:Orbitron,sans-serif;'
        f'font-size:1.3rem;font-weight:900;letter-spacing:0.15em;'
        f'text-shadow:{s["shadow"]}">{s["icon"]} {status}</span>'
        f'</div>'
    )
    sub = (
        f'<div style="color:#2d6080;font-size:0.75rem;margin-top:0.4rem;'
        f'letter-spacing:0.05em">{reason}</div>'
        if reason else ""
    )
    return badge + sub


def hud_label(text: str) -> str:
    return (
        f'<div style="font-family:Orbitron,sans-serif;font-size:0.6rem;'
        f'color:#2d6080;letter-spacing:0.2em;margin-bottom:0.4rem">{text}</div>'
    )


def idle_placeholder(icon: str, label: str) -> str:
    return f"""
    <div style="height:380px;display:flex;flex-direction:column;align-items:center;
                justify-content:center;border:1px dashed #0d3352;border-radius:3px;
                background:#060f1c;gap:1rem">
        <div style="font-family:Orbitron,sans-serif;font-size:3rem;color:#0d3352">{icon}</div>
        <div style="font-family:Orbitron,sans-serif;font-size:0.65rem;color:#2d6080;
                    letter-spacing:0.2em">{label}</div>
    </div>
    """


# ─────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────
for k, v in [("total", 0), ("alerts", 0), ("history", deque(maxlen=600))]:
    if k not in st.session_state:
        st.session_state[k] = v


def record_frame(status: str):
    st.session_state.total += 1
    if status in {"WARNING", "DANGER"}:
        st.session_state.alerts += 1
    st.session_state.history.append(status)


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙ SYSTEM CONFIG")
    inference_mode = st.radio("Inference Mode", ["Local Model", "API Backend"])
    api_url = None
    if inference_mode == "API Backend":
        api_url = st.text_input("API URL", "http://localhost:8000/api/v1/detect")
    model_path      = st.text_input("Model path", DrowsinessConfig.model_path)
    conf            = st.slider("Confidence", 0.05, 0.95, 0.35, 0.05)
    closed_eye_sec  = st.slider("Closed-eye alarm (s)", 0.5, 5.0, 2.0, 0.5)
    yawn_sec        = st.slider("Yawn warning (s)", 0.5, 5.0, 1.5, 0.5)
    st.divider()
    st.markdown("### 📷 CAMERA")
    cam_idx = st.number_input("Camera index", 0, 4, 0, 1)
    st.divider()
    if st.button("↺  RESET SESSION"):
        st.session_state.total   = 0
        st.session_state.alerts  = 0
        st.session_state.history.clear()
        st.rerun()
    st.divider()
    t = st.session_state.total
    a = st.session_state.alerts
    st.markdown(hud_label("SESSION STATS"), unsafe_allow_html=True)
    st.metric("Frames", t)
    st.metric("Alerts", a)
    st.metric("Alert %", f"{a/t*100:.1f}%" if t else "0.0%")

# ─────────────────────────────────────────────────────────────
# Model check
# ─────────────────────────────────────────────────────────────
cfg = DrowsinessConfig(
    conf_threshold=conf,
    closed_eye_seconds=closed_eye_sec,
    yawn_seconds=yawn_sec,
)

detector = None
if inference_mode == "Local Model":
    if not Path(model_path).exists():
        st.error("⚠  Model not found — set a valid path in the sidebar.")
        st.code("python train.py --data configs/data.yaml --model yolov8n.pt --epochs 50")
        st.stop()

    detector = YOLODrowsinessDetector(
        model_path, conf=cfg.conf_threshold, iou=cfg.iou_threshold, imgsz=cfg.imgsz
    )

def predict_frame(frame):
    if inference_mode == "Local Model":
        dets, _ = detector.predict(frame)
        return dets
    else:
        from src.detector import Detection
        _, buffer = cv2.imencode('.jpg', frame)
        try:
            resp = requests.post(api_url, files={"file": ("frame.jpg", buffer.tobytes(), "image/jpeg")}, timeout=1.5)
            if resp.status_code == 200:
                data = resp.json()
                return [Detection(label=d['label'], confidence=d['confidence'], box=(d['box']['x1'], d['box']['y1'], d['box']['x2'], d['box']['y2'])) for d in data]
        except Exception:
            pass
        return []

# ─────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────
tab_cam, tab_vid = st.tabs(["◉  WEBCAM  LIVE", "▶  VIDEO  UPLOAD"])


# ══════════════════════════════════════════════════════════════
# TAB 1 — WEBCAM LIVE
# ══════════════════════════════════════════════════════════════
with tab_cam:
    col_feed, col_panel = st.columns([3, 1], gap="medium")

    with col_panel:
        st.markdown(hud_label("STREAM CONTROL"), unsafe_allow_html=True)
        run = st.toggle("LIVE FEED", value=False)
        st.divider()
        st.markdown(hud_label("STATUS"), unsafe_allow_html=True)
        ph_status = st.empty()
        st.divider()
        st.markdown(hud_label("TELEMETRY"), unsafe_allow_html=True)
        ph_fps    = st.empty()
        ph_det    = st.empty()
        ph_fn     = st.empty()

    with col_feed:
        ph_feed = st.empty()

    # Idle
    if not run:
        ph_feed.markdown(idle_placeholder("◉", "CAMERA OFFLINE — TOGGLE TO START"),
                         unsafe_allow_html=True)
        ph_status.markdown(render_status("OK", "standby"), unsafe_allow_html=True)
    else:
        cap = cv2.VideoCapture(int(cam_idx))
        if not cap.isOpened():
            st.error(f"Cannot open camera {cam_idx}")
        else:
            logic  = DrowsinessLogic(closed_eye_sec, yawn_sec)
            t_prev = time.time()
            frame_n = 0

            while run:
                ok, frame = cap.read()
                if not ok:
                    break

                detections = predict_frame(frame)
                status, reason, _ = logic.update(
                    [d.label for d in detections],
                    closed_eye_classes=cfg.closed_eye_classes,
                    yawn_classes=cfg.yawn_classes,
                )
                record_frame(status)
                output = YOLODrowsinessDetector.draw(frame, detections, status, reason)

                now   = time.time()
                fps   = 1.0 / max(now - t_prev, 1e-6)
                t_prev = now
                frame_n += 1

                ph_feed.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB),
                              use_container_width=True)
                ph_status.markdown(render_status(status, reason), unsafe_allow_html=True)
                ph_fps.markdown(
                    f'<span style="color:#2d6080;font-size:0.75rem">'
                    f'FPS &nbsp;<span style="color:#00d4ff">{fps:.1f}</span></span>',
                    unsafe_allow_html=True)
                ph_det.markdown(
                    f'<span style="color:#2d6080;font-size:0.75rem">'
                    f'DETECTIONS &nbsp;<span style="color:#00d4ff">{len(detections)}</span></span>',
                    unsafe_allow_html=True)
                ph_fn.markdown(
                    f'<span style="color:#2d6080;font-size:0.75rem">'
                    f'FRAME &nbsp;<span style="color:#00d4ff">{frame_n}</span></span>',
                    unsafe_allow_html=True)

            cap.release()


# ══════════════════════════════════════════════════════════════
# TAB 2 — VIDEO UPLOAD
# ══════════════════════════════════════════════════════════════
with tab_vid:
    col_main, col_side = st.columns([3, 1], gap="medium")

    with col_side:
        st.markdown(hud_label("PROCESSING CONFIG"), unsafe_allow_html=True)
        max_frames = st.slider("Max frames", 30, 3000, 300, 30)
        st.divider()
        st.markdown(hud_label("LIVE STATUS"), unsafe_allow_html=True)
        vph_status = st.empty()
        st.divider()
        st.markdown(hud_label("FRAME INFO"), unsafe_allow_html=True)
        vph_info = st.empty()
        st.divider()
        st.markdown(hud_label("RESULTS"), unsafe_allow_html=True)
        vph_m1 = st.empty()
        vph_m2 = st.empty()
        vph_m3 = st.empty()

    with col_main:
        file    = st.file_uploader("DROP VIDEO FILE",
                                   type=["mp4", "avi", "mov", "mkv"],
                                   key="vid_up")
        vph_feed = st.empty()

    if not file:
        vph_feed.markdown(idle_placeholder("▶", "AWAITING VIDEO INPUT"),
                          unsafe_allow_html=True)
        vph_status.markdown(render_status("OK", "no file"), unsafe_allow_html=True)
    else:
        tfile = tempfile.NamedTemporaryFile(delete=False,
                                            suffix=Path(file.name).suffix)
        tfile.write(file.read())
        cap = cv2.VideoCapture(tfile.name)

        logic    = DrowsinessLogic(closed_eye_sec, yawn_sec)
        progress = st.progress(0.0)
        frame_n  = 0
        danger_n = 0

        while cap.isOpened() and frame_n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            detections = predict_frame(frame)
            status, reason, _ = logic.update(
                [d.label for d in detections],
                closed_eye_classes=cfg.closed_eye_classes,
                yawn_classes=cfg.yawn_classes,
            )
            record_frame(status)
            if status in {"WARNING", "DANGER"}:
                danger_n += 1

            output = YOLODrowsinessDetector.draw(frame, detections, status, reason)
            vph_feed.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB),
                           use_container_width=True)
            vph_status.markdown(render_status(status, reason), unsafe_allow_html=True)

            progress.progress(min(frame_n / max(max_frames, 1), 1.0))
            vph_info.markdown(
                f'<span style="color:#2d6080;font-size:0.75rem">'
                f'FRAME <span style="color:#00d4ff">{frame_n}</span> / {max_frames}'
                f'&nbsp;|&nbsp;ALERTS <span style="color:#ff2d55">{danger_n}</span></span>',
                unsafe_allow_html=True)
            frame_n += 1

        cap.release()
        progress.progress(1.0)

        rate = danger_n / max(frame_n, 1) * 100
        vph_m1.metric("Frames processed", frame_n)
        vph_m2.metric("Alert frames", danger_n)
        vph_m3.metric("Alert rate", f"{rate:.1f}%")
        st.success(f"✔  Done — {frame_n} frames · {danger_n} alerts ({rate:.1f}%)")


# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="height:1px;background:linear-gradient(90deg,transparent,#0d3352,transparent);
            margin-top:2.5rem"></div>
<div style="text-align:center;padding:0.6rem;font-size:0.6rem;color:#1a3a50;
            font-family:'Share Tech Mono',monospace;letter-spacing:0.15em">
    DROWSGUARD · REAL-TIME DRIVER MONITORING · YOLO-BASED DETECTION
</div>
""", unsafe_allow_html=True)