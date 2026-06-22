from pathlib import Path

import joblib
import tensorflow as tf
from sklearn.datasets import load_breast_cancer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "breast_cancer_ann.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.joblib"

print("Loading saved model and scaler...")

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("Model and scaler loaded successfully!")

data = load_breast_cancer()

sample = data.data[0].reshape(1, -1)
actual_label = data.target[0]

sample_scaled = scaler.transform(sample)

probability = model(sample_scaled, training=False).numpy()[0][0]

predicted_label = 1 if probability >= 0.5 else 0

print("\nPrediction result:")
print(f"Predicted: {data.target_names[predicted_label]}")
print(f"Actual: {data.target_names[actual_label]}")
print(f"Model output probability: {probability:.4f}")