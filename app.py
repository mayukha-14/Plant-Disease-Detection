"""Run: streamlit run app.py"""
import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

from recommendations import recommend
from src import config, models

MODEL_PATH = Path(config.MODEL_DIR) / "best_model.keras"
CLASSES_PATH = Path(config.MODEL_DIR) / "class_names.json"

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")
st.title("🌿 Plant Disease Detector")


@st.cache_resource
def load():
    return keras.models.load_model(MODEL_PATH), json.loads(CLASSES_PATH.read_text())


if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
    st.error("Put best_model.keras and class_names.json in the models/ folder.")
    st.stop()

model, classes = load()
st.caption("Works only for these classes: " + ", ".join(classes))
upload = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if upload:
    try:
        picture = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    except Exception:
        st.error("This file could not be read as an image.")
        st.stop()
    size = (config.IMG_SIZE, config.IMG_SIZE)
    image = np.asarray(picture.resize(size, Image.BILINEAR), dtype="float32") / 255.0
    start = time.perf_counter()
    heatmap, probs = models.grad_cam(model, image)
    elapsed = time.perf_counter() - start
    best = int(probs.argmax())
    label = classes[best].replace("_", " ")

    left, right = st.columns(2)
    left.image(image, caption="Uploaded leaf")
    right.image(models.overlay(image, heatmap), caption="Grad-CAM: model attention")
    st.subheader(f"Detected: {label}")
    st.metric("Confidence", f"{probs[best]:.1%}")
    if probs[best] < 0.60:
        st.warning("Low confidence. Try a clearer photo of one leaf on a plain background.")
    else:
        st.info("Suggested action: " + recommend(classes[best]))
    st.caption(f"Prediction and heatmap took {elapsed:.2f} s")
    st.write("Top 3:")
    for i in probs.argsort()[::-1][:3]:
        st.progress(float(probs[i]), text=f"{classes[i]}: {probs[i]:.1%}")
