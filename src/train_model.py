from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
import joblib
tf.keras.utils.set_random_seed(42)

print("Loading dataset...")

data = load_breast_cancer()

X = data.data
y = data.target

print("Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Scaling data...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data scaled successfully!")

print("Building Neural Network...")

model = tf.keras.Sequential([
    tf.keras.Input(shape=(30,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

print("Compiling model...")

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
    run_eagerly=True
)

print("Training model...")

for epoch in range(100):
    loss, accuracy = model.train_on_batch(
        X_train_scaled,
        y_train
    )

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/100 - "
            f"loss: {loss:.4f} - "
            f"accuracy: {accuracy:.4f}"
        )

print("Model training completed!")

print("\nTesting model...")

test_probabilities = model(
    X_test_scaled,
    training=False
).numpy().flatten()

test_predictions = (test_probabilities >= 0.5).astype(int)

test_accuracy = accuracy_score(y_test, test_predictions)

print(f"Test accuracy: {test_accuracy:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=data.target_names
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))
print("\nSaving model and scaler...")

model.save("models/breast_cancer_ann.keras")
joblib.dump(scaler, "models/scaler.joblib")

print("Model saved to models/breast_cancer_ann.keras")
print("Scaler saved to models/scaler.joblib") 

