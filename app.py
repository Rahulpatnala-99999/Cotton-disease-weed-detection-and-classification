import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# ------------------------
# Page setup
# ------------------------
st.set_page_config(
    page_title="Cotton Crop Intelligence",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Cotton Crop Intelligence System")
st.write("Detect **cotton leaf diseases** or **weed types** using AI")

# ------------------------
# Load models (cached)
# ------------------------
@st.cache_resource
def load_models():
    disease_model = load_model("cotton_disease_model_v1.h5")
    weed_model = load_model("cotton_weed_model_v1.keras")
    return disease_model, weed_model

disease_model, weed_model = load_models()

# ------------------------
# ✅ CORRECT CLASS ORDER (MATCHES TRAINING)
# ------------------------

# ALPHABETICAL — matches flow_from_directory
disease_classes = [
    "Bacterial Blight",
    "Curl Virus",
    "Healthy Leaf",
    "Herbicide Growth Damage",
    "Leaf Redding",
    "Leaf Variegation"
]

weed_classes = [
    "Carpetweeds",
    "Morningglory",
    "PalmerAmaranth",
    "Purslane",
    "Waterhemp"
]

# ------------------------
# Image preprocessing
# ------------------------
def preprocess_image(img):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ------------------------
# UI controls
# ------------------------
task = st.radio(
    "What do you want to detect?",
    ["Leaf Disease", "Weed Type"]
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

# ------------------------
# Prediction
# ------------------------
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    img_array = preprocess_image(img)

    if st.button("🔍 Predict"):
        if task == "Leaf Disease":
            preds = disease_model.predict(img_array)[0]
            idx = np.argmax(preds)
            st.success(f"🌱 Disease: **{disease_classes[idx]}**")
            st.info(f"Confidence: **{preds[idx] * 100:.2f}%**")

        else:
            preds = weed_model.predict(img_array)[0]
            idx = np.argmax(preds)
            st.success(f"🌾 Weed: **{weed_classes[idx]}**")
            st.info(f"Confidence: **{preds[idx] * 100:.2f}%**")
