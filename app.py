
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.set_page_config(
    page_title="Parkinson's Detection",
    page_icon="🧠"
)

st.title("🧠 Parkinson's Disease Detection")
st.write("Upload an image for an educational AI classification.")

MODEL_PATH = "parkinson_detection_v1.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model file is missing.")
    st.stop()

model = load_model()

uploaded = st.file_uploader(
    "Upload image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, use_container_width=True)

    if st.button("Analyze Image"):
        img = img.resize((224, 224))
        arr = np.array(img, dtype=np.float32)
        arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
        arr = np.expand_dims(arr, axis=0)

        score = float(model.predict(arr, verbose=0)[0][0])

        st.subheader("Prediction")
        st.write(f"Parkinson class score: {score:.2%}")

        if score >= 0.5:
            st.warning("Model prediction: Parkinson class")
        else:
            st.success("Model prediction: Healthy class")

st.caption(
    "Educational prototype only. Not validated for medical diagnosis."
)
