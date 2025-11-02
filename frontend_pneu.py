import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# ===============================
# ✅ PAGE CONFIG
# ===============================
st.set_page_config(page_title="Pneumonia Detection", page_icon="🩻", layout="centered")

st.title("🩺 Pneumonia Detection using CNN")
st.write("Upload a Chest X-ray image, and this AI model will predict whether it shows signs of **Pneumonia** or is **Normal**.")

# ===============================
# ✅ LOAD TRAINED MODEL
# ===============================
@st.cache_resource
def load_pneumonia_model():
    model = load_model("best_pneumonia_model.keras")
    return model

model = load_pneumonia_model()

# ===============================
# ✅ PREDICTION FUNCTION
# ===============================
def predict_image(image):
    # Convert PIL image to array
    img = np.array(image)

    # Resize and normalize
    img = cv2.resize(img, (150, 150))
    img = np.expand_dims(img, axis=0) / 255.0

    # Predict
    pred = model.predict(img)[0][0]
    label = "Pneumonia" if pred > 0.5 else "Normal"
    confidence = pred if pred > 0.5 else 1 - pred

    return label, float(confidence)

# ===============================
# ✅ IMAGE UPLOAD SECTION
# ===============================
uploaded_file = st.file_uploader("📁 Upload a Chest X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-ray", use_column_width=True)

    if st.button("🔍 Predict"):
        with st.spinner("Analyzing X-ray..."):
            label, confidence = predict_image(image)

        st.markdown(f"### 🩺 **Prediction:** {label}")
        st.markdown(f"**Confidence:** {confidence:.2f}")

        if label == "Pneumonia":
            st.error("⚠️ The image shows signs of Pneumonia. Please consult a doctor.")
        else:
            st.success("✅ The image appears Normal. No Pneumonia detected.")

st.markdown("---")
st.caption("Model trained using Chest X-ray dataset (NORMAL vs PNEUMONIA) — CNN built with TensorFlow & Keras.")
