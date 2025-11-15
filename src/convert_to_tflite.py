import tensorflow as tf
import os

MODEL_DIR = "models"
KERAS_MODEL = os.path.join(MODEL_DIR, "gesture_model.keras")
TFLITE_MODEL = os.path.join(MODEL_DIR, "gesture_model.tflite")

print("Loading Keras model...")
model = tf.keras.models.load_model(KERAS_MODEL)
print("Model loaded.")

print("\nConverting to TFLite (SAFE settings)...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# IMPORTANT FIXES
converter._experimental_lower_tensor_list_ops = False
converter._experimental_enable_mlir_converter = False

tflite_model = converter.convert()

with open(TFLITE_MODEL, "wb") as f:
    f.write(tflite_model)

print("\nConversion complete!")
print(f"Saved TFLite model at: {TFLITE_MODEL}")
