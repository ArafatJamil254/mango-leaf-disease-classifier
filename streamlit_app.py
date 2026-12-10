"""Mango leaf disease classifier, Streamlit version.

Same model and prediction code as the Flask app (model/predict.py),
just a different front end so it can run on Streamlit Community Cloud,
which gives 1 GB RAM on the free plan — more than Render's 512 MB.

Run locally with: streamlit run streamlit_app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from PIL import Image

from model.predict import WEIGHTS, load_model, predict_image

st.set_page_config(page_title="Mango Leaf Disease Classifier")

st.title("Mango Leaf Disease Classifier")
st.write("Upload a photo of a mango leaf and the model will tell you "
         "which disease it has, if any. Trained on 3,000 real leaf "
         "images (MLDID v1), 5 classes, 97.3% validation accuracy.")

if not WEIGHTS.is_file():
    st.warning("The model file (model/mango_cnn.pth) is not here yet, "
               "so predictions will not work until it is added.")
    st.stop()

# load once and keep it around, same as the Flask app does
if "model" not in st.session_state:
    st.session_state.model, st.session_state.classes = load_model()

uploaded = st.file_uploader("Choose a leaf photo",
                            type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Your leaf", use_container_width=True)

    if st.button("Predict"):
        with st.spinner("Checking the leaf..."):
            scores = predict_image(st.session_state.model,
                                   st.session_state.classes, image)

        best, confidence = scores[0]
        st.subheader(f"{best} — {confidence * 100:.1f}% sure")

        st.write("All five classes:")
        for name, prob in scores:
            st.write(f"{name}: {prob * 100:.1f}%")
            st.progress(prob)
