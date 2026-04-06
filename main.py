import streamlit as st
import cv2
import numpy as np
import time
from ultralytics import YOLO
from PIL import Image
import io

# ── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="YOLO Vision Pro",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 YOLO Vision Pro")
st.caption("Real-Time Object Detection (Image Mode)")

# ── Load Model ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# ── Sidebar ─────────────────────────────────────────────────
conf_thresh = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, 0.4)

# ── Upload Image ────────────────────────────────────────────
uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # ── YOLO Detection ───────────────────────────────────────
    start = time.time()
    results = model(frame, conf=conf_thresh)
    inference_time = (time.time() - start) * 1000

    # Copy frame for drawing
    output = frame.copy()
    counts = {}

    # ── Draw Boxes ───────────────────────────────────────────
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Count objects
            counts[label] = counts.get(label, 0) + 1

            # Draw rectangle
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Label text
            text = f"{label} {conf:.2f}"
            cv2.putText(output, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # ── Convert to RGB ───────────────────────────────────────
    original_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    labeled_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

    # ── Display Images ───────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(original_rgb, channels="RGB")

    with col2:
        st.subheader("Labeled Image (YOLO Output)")
        st.image(labeled_rgb, channels="RGB")

    # ── Metrics ──────────────────────────────────────────────
    st.markdown("### 📊 Detection Summary")

    total = sum(counts.values())
    st.success(f"Detected {total} objects in {inference_time:.0f} ms")

    for obj, count in counts.items():
        st.write(f"**{obj}**: {count}")

    # ── Download Button ──────────────────────────────────────
    img_pil = Image.fromarray(labeled_rgb)
    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG")

    st.download_button(
        label="⬇ Download Labeled Image",
        data=buf.getvalue(),
        file_name="yolo_output.jpg",
        mime="image/jpeg"
    )