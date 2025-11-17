"""Copilot Header: Streamlit application for real-vs-ai project.
Provides interactive upload, prediction, Grad-CAM visualization, and JSON report download.
"""
from __future__ import annotations
import json
import time
from datetime import datetime
import sys
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
# Logging (loguru removed; standard logging used)
import logging
logger = logging.getLogger(__name__)

# Ensure project root and src directory are on path when executed via "streamlit run src/app_streamlit.py"
_root = Path(__file__).resolve().parent.parent
_src_dir = Path(__file__).resolve().parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

# Local imports (removed leading dots / package prefix)
from inference import load_model, predict_image_bytes
from explainability import find_last_conv_layer, make_gradcam_heatmap, overlay_heatmap, prepare_image_for_model
from utils import read_image_bytes

st.set_page_config(page_title="Real vs AI Image Detector", layout="centered")
st.title("🔍 Real vs AI Image Detector")
st.write("Upload an image to classify whether it is a real photograph or AI-generated.")

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded:
    bytes_data = uploaded.getvalue()
    img = read_image_bytes(bytes_data)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Predicting..."):
        result = predict_image_bytes(bytes_data)
    st.success(f"Prediction: {result['label']} (confidence {result['confidence']:.4f})")
    st.json(result)

    # Grad-CAM
    try:
        arr = prepare_image_for_model(img)
        last_conv = find_last_conv_layer(model)
        heatmap = make_gradcam_heatmap(arr, model, last_conv)
        original = np.array(img.resize((224, 224)))
        overlay = overlay_heatmap(original, heatmap)
        st.subheader("Grad-CAM Overlay")
        st.image(Image.fromarray(overlay), caption="Grad-CAM", use_column_width=True)
    except Exception as e:
        st.error(f"Grad-CAM failed: {e}")

    # Download JSON report
    report = {
        "label": result["label"],
        "confidence": result["confidence"],
        "all": result["all"],
        "model": model.name,
        "timestamp": datetime.utcnow().isoformat(),
    }
    st.download_button(
        label="Download JSON Report",
        data=json.dumps(report, indent=2),
        file_name=f"report_{int(time.time())}.json",
        mime="application/json"
    )
else:
    st.info("Please upload an image to start.")
