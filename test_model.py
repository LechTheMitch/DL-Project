
import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import json
from pathlib import Path

MODEL_PATH = Path("models/arabic_ocr_cnn.keras")
CLASSES_PATH = Path("models/class_names.json")

print("Backend:", keras.backend.backend())

with open(CLASSES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

print("Number of classes:", len(class_names))

model = keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
