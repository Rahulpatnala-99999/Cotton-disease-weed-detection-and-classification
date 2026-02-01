import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

st.set_page_config(
    page_title="Cotton Crop Intelligence",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Cotton Crop Intelligence System")
st.write("Detect cotton **leaf diseases** or **weed types** using AI")

@st.cache_resource
def load_models():
    disease_model = load_model("cotton_disease_model_v1.h5")
    weed_model = load_model("cotton_weed_model_v1.keras")
    return disease_model, weed_model

disease_model, weed_model = load_models()

disease_classes = [
    "Healthy Leaf",
    "Bacterial Blight",
    "Curl Virus",
    "Leaf Variegation",
    "Leaf Redding",
    "Herbicide Growth Damage"
]

weed_classes = [
    "Carpetweeds",
    "Morningglory",
    "PalmerAmaranth",
    "Purslane",
    "Waterhemp"
]

def preprocess_image(img):
    img = img.resize((224, 224))
    arr = image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)

task = st.radio("Select task", ["Leaf Disease", "Weed Type"])

uploaded_file = st.file_uploader("Upload image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image")

    if st.button("Predict"):
        img_arr = preprocess_image(img)

        if task == "Leaf Disease":
            preds = disease_model.predict(img_arr)[0]
            idx = np.argmax(preds)
            st.success(f"Disease: {disease_classes[idx]}")
            st.info(f"Confidence: {preds[idx]*100:.2f}%")
        else:
            preds = weed_model.predict(img_arr)[0]
            idx = np.argmax(preds)
            st.success(f"Weed: {weed_classes[idx]}")
            st.info(f"Confidence: {preds[idx]*100:.2f}%")
