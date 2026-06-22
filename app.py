from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from sklearn.datasets import load_breast_cancer


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "breast_cancer_ann.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.joblib"


st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🩺",
    layout="wide"
)

st.title("Breast Cancer Tumour Classification")
st.write(
    "Enter the tumour measurements below to classify the tumour "
    "as malignant or benign."
)


@st.cache_resource
def load_saved_files():
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


model, scaler = load_saved_files()
data = load_breast_cancer()

input_values = []

column1, column2 = st.columns(2)

for index, feature_name in enumerate(data.feature_names):
    default_value = float(np.mean(data.data[:, index]))

    selected_column = column1 if index % 2 == 0 else column2

    with selected_column:
        
        value = st.number_input(
            label=feature_name.title(),
            min_value=0.0,
            value=default_value,
            step=0.0001,
            format="%.4f"
        )



    input_values.append(value)


if st.button("Predict Tumour Type", type="primary"):
    sample = np.array(input_values).reshape(1, -1)
    sample_scaled = scaler.transform(sample)

    probability_benign = float(
        model(sample_scaled, training=False).numpy()[0][0]
    )

    if probability_benign >= 0.5:
        prediction = "Benign"
        confidence = probability_benign
        st.success(f"Prediction: {prediction}")
    else:
        prediction = "Malignant"
        confidence = 1 - probability_benign
        st.error(f"Prediction: {prediction}")

    st.write(f"Confidence: {confidence * 100:.2f}%")
    st.caption("This project is for educational purposes only.")

