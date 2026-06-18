import tensorflow as tf
import os

model_path = "../model.h5"
print("Attempting to load model with compile=False...")
try:
    model = tf.keras.models.load_model(model_path, compile=False)
    print("SUCCESS: Model loaded successfully with compile=False!")
    print("Model inputs:", model.inputs)
    print("Model outputs:", model.outputs)
except Exception as e:
    print("FAILED:", e)
