import streamlit as st
import cv2
import numpy as np
import time
import os
import tempfile
from datetime import datetime
from PIL import Image
import io

from utils.detector import YOLODetector
from utils.drawing import DrawingUtils
from utils.storage import StorageUtils

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YOLO Vision Pro",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load CSS ───────────────────────────────────────────────────────────────────
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

if os.path.exists("assets/style.css"):
    local_css("assets/style.css")

# ── Initialize Components ──────────────────────────────────────────────────────
detector = YOLODetector(model_path="models/yolov8n.pt")
drawing  = DrawingUtils(detector.get_targets())
storage  = StorageUtils()

# ── Session State ──────────────────────────────────────────────────────────────
for k, v in {
    "running": False,
    "frame_count": 0,
    "total_detections": 0,
    "log": [],
    "trail_points": {},
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    st.session_state.log.insert(0, f"[{ts}]  {msg}")
    if len(st.session_state.log) > 30:
        st.session_state.log.pop()

# ── UI Header ──────────────────────────────────────────────────────────────────
st.markdown('<div class="yolo-header">PURE-SIGHT</div>', unsafe_allow_html=True)
st.markdown('<div class="yolo-sub">PROFESSIONAL VISION ANALYTICS • AZURE SERIES</div>', unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-section">⚙ MODE</div>', unsafe_allow_html=True)
    mode = st.radio("Navigation Mode", ["📷 Image Upload", "🎥 Live Webcam", "🖼 Results Gallery"], label_visibility="collapsed")

    st.markdown('<div class="sidebar-section">🎛 DETECTION</div>', unsafe_allow_html=True)
    conf_thresh = st.slider("Confidence Threshold", 0.1, 0.95, 0.4, 0.05)
    
    st.markdown('<div class="sidebar-section">🎨 DISPLAY</div>', unsafe_allow_html=True)
    show_conf  = st.checkbox("Show Confidence %", True)
    show_count = st.checkbox("Show Count Panel",  True)
    show_trails= st.checkbox("Motion Trails",     True)
    blur_persons=st.checkbox("Privacy Blur (Persons)", False)

    st.markdown('<div class="sidebar-section">💾 OUTPUT</div>', unsafe_allow_html=True)
    save_auto = st.checkbox("Auto-save Results", True)
    overlay_hud = st.checkbox("Overlay HUD on Photo", False)
    save_video = st.checkbox("Record Video", False)

    st.markdown("---")
    if st.button("🗑 Clear Logs"):
        st.session_state.log = []
        st.rerun()

cfg = {
    "conf": conf_thresh,
    "show_conf": show_conf,
    "show_count": show_count,
    "trails": show_trails,
    "blur": blur_persons,
}

# ─────────────────────────────────────────────────────────────────────────────
#  IMAGE MODE
# ─────────────────────────────────────────────────────────────────────────────
if mode == "📷 Image Upload":
    uploaded = st.file_uploader(
        "Drop an image here", type=["jpg","jpeg","png","bmp","webp"],
        label_visibility="collapsed"
    )

    if uploaded:
        img_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        frame = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

        t0 = time.time()
        results = detector.detect(frame, conf=conf_thresh)
        inf_ms  = (time.time()-t0)*1000

        out, counts, _ = drawing.draw_detections(
            frame.copy(), results, cfg, {}
        )
        if overlay_hud:
            out = drawing.draw_hud(out, 0, inf_ms, counts, cfg, False)

        # Display
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        st.image(rgb, use_container_width=True)

        # ── Analysis Section ─────────────────────────────────────────────────────────
        st.markdown('<div class="sidebar-section" style="margin-top:20px; border-top:1px solid rgba(148, 163, 184, 0.1); border-bottom:none;">🔍 DETECTION ANALYSIS</div>', unsafe_allow_html=True)

        # Metrics row
        total = sum(counts.values())
        persons   = counts.get("Person", 0)
        vehicles  = sum(v for k,v in counts.items() if k != "Person")

        st.markdown(f"""
        <div class="metric-grid">
          <div class="metric-card">
            <div class="metric-val">{total}</div>
            <div class="metric-lbl">Total Objects</div>
          </div>
          <div class="metric-card">
            <div class="metric-val">{persons}</div>
            <div class="metric-lbl">Persons</div>
          </div>
          <div class="metric-card">
            <div class="metric-val">{vehicles}</div>
            <div class="metric-lbl">Vehicles</div>
          </div>
          <div class="metric-card">
            <div class="metric-val">{inf_ms:.0f}<span style="font-size:0.9rem">ms</span></div>
            <div class="metric-lbl">Inference</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Labels/Badges mapping
        badge_map = {"Person":"badge-person","Car":"badge-car","Truck":"badge-truck",
                     "Bus":"badge-bus","Motorcycle":"badge-moto","Bicycle":"badge-bicycle"}
        
        if counts:
            badges_html = '<div class="badge-grid">'
            for name, cnt in counts.items():
                cls = badge_map.get(name,"badge-person")
                badges_html += f'<span class="badge {cls}">◆ {name} × {cnt}</span>'
            badges_html += '</div>'
            st.markdown(badges_html, unsafe_allow_html=True)

        # Save result
        if save_auto:
            saved_file = storage.save_result(out, counts, inf_ms)
            log(f"Result saved: {saved_file}")

        # Download
        pil = Image.fromarray(rgb)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=95)
        st.download_button("⬇ Download Result", buf.getvalue(),
                           "yolo_output.jpg", "image/jpeg")
        log(f"Image processed — {total} objects in {inf_ms:.0f}ms")

# ─────────────────────────────────────────────────────────────────────────────
#  LIVE WEBCAM MODE
# ─────────────────────────────────────────────────────────────────────────────
elif mode == "🎥 Live Webcam":
    col1, col2, col3 = st.columns([2,2,2])
    with col1:
        start_btn = st.button("▶  START LIVE", key="start")
    with col2:
        stop_btn  = st.button("⏹  STOP",       key="stop")
    with col3:
        snap_btn  = st.button("📸  SNAPSHOT",  key="snap")

    if start_btn:
        st.session_state.running = True
        st.session_state.frame_count = 0
        st.session_state.total_detections = 0
        log("Live session started")

    if stop_btn:
        st.session_state.running = False
        log("Live session stopped")

    # Status
    if st.session_state.running:
        st.markdown('<div class="status-live"><div class="status-dot"></div> LIVE DETECTION ACTIVE</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.72rem;color:#8892a4;">◼ STREAM INACTIVE — Press START</div>', unsafe_allow_html=True)

    # Metrics placeholders
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    fps_ph    = m_col1.empty()
    frame_ph  = m_col2.empty()
    detect_ph = m_col3.empty()
    inf_ph    = m_col4.empty()

    video_ph = st.empty()
    log_ph   = st.empty()

    writer = None
    if st.session_state.running:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not cap.isOpened():
            st.error("❌ Cannot open webcam.")
            st.session_state.running = False
        else:
            if save_video:
                tmp_video = tempfile.NamedTemporaryFile(suffix=".avi", delete=False)
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                writer = cv2.VideoWriter(tmp_video.name, fourcc, 20.0, (1280, 720))

            prev_time = time.time()
            trail_points = st.session_state.trail_points

            while st.session_state.running:
                ret, frame = cap.read()
                if not ret: break

                st.session_state.frame_count += 1
                t0 = time.time()
                results = detector.detect(frame, conf=conf_thresh)
                inf_ms = (time.time()-t0)*1000

                now = time.time()
                fps = 1 / max(now - prev_time, 0.001)
                prev_time = now

                out, counts, trail_points = drawing.draw_detections(
                    frame.copy(), results, cfg, trail_points
                )
                st.session_state.trail_points = trail_points
                
                total = sum(counts.values())
                st.session_state.total_detections += total

                if overlay_hud:
                    out = drawing.draw_hud(out, fps, inf_ms, counts, cfg, save_video)

                if writer: writer.write(out)

                if snap_btn:
                    saved_file = storage.save_result(out, counts, inf_ms)
                    log(f"Snapshot saved: {saved_file}")

                rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
                video_ph.image(rgb, use_container_width=True)

                fps_ph.metric("FPS", f"{fps:.1f}")
                frame_ph.metric("Frames", st.session_state.frame_count)
                detect_ph.metric("Detections", st.session_state.total_detections)
                inf_ph.metric("Inference", f"{inf_ms:.0f}ms")

                log_lines = "\n".join(st.session_state.log[:10])
                log_ph.markdown(f'<div class="log-panel">{log_lines.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)
                time.sleep(0.01)

            cap.release()
            if writer: writer.release()

# ─────────────────────────────────────────────────────────────────────────────
#  GALLERY MODE
# ─────────────────────────────────────────────────────────────────────────────
elif mode == "🖼 Results Gallery":
    history = storage.get_history()
    
    if not history:
        st.info("No saved results found. Process an image or take a snapshot in Live Mode.")
    else:
        st.markdown(f"Found {len(history)} saved results")
        
        cols = st.columns(3)
        for i, entry in enumerate(history):
            with cols[i % 3]:
                if os.path.exists(entry["path"]):
                    img = Image.open(entry["path"])
                    st.image(img, use_container_width=True)
                    
                    st.markdown(f"""
                    <div class="gallery-card">
                        <div style="color:var(--neon-green); font-family:'Share Tech Mono'; font-size:0.8rem;">
                            {entry['timestamp']}
                        </div>
                        <div style="font-size:0.75rem; color:var(--text-dim);">
                            Total: {entry['total']} | Inf: {entry['inference_ms']}ms
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    with open(entry["path"], "rb") as f:
                        st.download_button(f"Download", f.read(), entry["filename"], "image/jpeg", key=f"dl_{i}")
                else:
                    st.warning(f"File missing: {entry['filename']}")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;font-family:\'Share Tech Mono\',monospace;'
    'font-size:0.65rem;color:#3a4455;letter-spacing:3px;">'
    'YOLO VISION PRO  ·  POWERED BY ULTRALYTICS  ·  BUILT WITH STREAMLIT'
    '</div>',
    unsafe_allow_html=True
)