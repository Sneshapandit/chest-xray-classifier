import streamlit as st

from src.config import BACKBONES
from src.predict import LungClassifier

st.set_page_config(page_title="Lung Disease Classifier", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_classifier(model_key):
    return LungClassifier(model_key)


st.title("Chest X-Ray Lung Disease Classifier")
st.caption("Research demo only. It is not a medical device and must not be used for diagnosis.")

model_key = st.selectbox("Model", list(BACKBONES), format_func=lambda key: BACKBONES[key]["name"])
uploaded_file = st.file_uploader("Upload a chest X-ray", type=["jpg", "jpeg", "png"])

if uploaded_file:
    st.image(uploaded_file, caption="Uploaded image", width=400)
    if st.button("Classify"):
        try:
            classifier = load_classifier(model_key)
            with st.spinner("Analysing..."):
                label, confidence = classifier.predict(uploaded_file)
            st.success(f"Prediction: {label.replace('_', ' ')} ({confidence:.1%} model confidence)")
        except FileNotFoundError as error:
            st.error(str(error))
