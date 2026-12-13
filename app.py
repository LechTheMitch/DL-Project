
import os
os.environ["KERAS_BACKEND"] = "torch"

import json
import numpy as np
import gradio as gr
import keras

from pathlib import Path
from PIL import Image


# ==========================================
# 1. Load Model and Class Names
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "arabic_ocr_cnn.keras"
CLASSES_PATH = BASE_DIR / "models" / "class_names.json"

print("Loading model...")

model = keras.models.load_model(MODEL_PATH)

with open(CLASSES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

print("Model loaded successfully!")
print("Number of classes:", len(class_names))


# ==========================================
# 2. Image Preprocessing
# ==========================================

def preprocess_image(image):

    if image is None:
        raise gr.Error("Please upload or draw a character first.")

    # Handle Gradio Sketchpad dictionary output
    if isinstance(image, dict):

        # Get the final composed image
        image = image.get("composite")

        if image is None:
            raise gr.Error("Could not read the drawn character.")

    # Convert image to PIL if needed
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.array(image))

    # Convert image to grayscale
    image = image.convert("L")

    # Resize image to 32x32 using Lanczos
    image = image.resize(
        (32, 32),
        Image.Resampling.LANCZOS
    )

    # Convert image to NumPy array
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Invert pixel values
    image_array = 255.0 - image_array

    # Normalize pixel values
    image_array = image_array / 255.0

    # Add channel dimension and batch dimension
    model_input = image_array[np.newaxis, ..., np.newaxis]

    # Create preprocessed image preview
    preview_array = (image_array * 255).astype(np.uint8)

    preview = Image.fromarray(preview_array)

    # Enlarge preview
    preview = preview.resize(
        (256, 256),
        Image.Resampling.NEAREST
    )

    return model_input, preview



# ==========================================
# 3. Prediction
# ==========================================

def predict_character(image):

    # Preprocess input image
    model_input, preview = preprocess_image(image)

    # Get model predictions
    predictions = model.predict(
        model_input,
        verbose=0
    )[0]

    # Get indices of the top 3 predictions
    top_indices = np.argsort(predictions)[-3:][::-1]

    # Prepare prediction results
    results = {
        class_names[index]: float(predictions[index])
        for index in top_indices
    }

    return results, preview


# ==========================================
# 4. Gradio Interface
# ==========================================

with gr.Blocks(title="Arabic Character Recognition") as demo:

    gr.Markdown(
        """
        # Arabic Character Recognition

        Recognize handwritten Arabic characters using our CNN model.

        Upload an image or draw a character to get predictions.
        """
    )

    with gr.Row():

        # Input Section
        with gr.Column():

            with gr.Tab("Upload Image"):

                upload_input = gr.Image(
                    label="Upload Character Image",
                    type="pil",
                    image_mode="L"
                )

                upload_button = gr.Button(
                    "Recognize Character",
                    variant="primary"
                )

            with gr.Tab("Draw Character"):

                sketch_input = gr.Sketchpad(
                    label="Draw an Arabic Character",
                    type="pil",
                    image_mode="L",
                    height=500,
                    width=500
                )

                sketch_button = gr.Button(
                    "Recognize Character",
                    variant="primary"
                )

        # Output Section
        with gr.Column():

            prediction_output = gr.Label(
                label="Top 3 Predictions",
                num_top_classes=3
            )

            processed_output = gr.Image(
                label="Preprocessed Image",
                type="pil"
            )

    # Connect Upload Button
    upload_button.click(
        fn=predict_character,
        inputs=upload_input,
        outputs=[
            prediction_output,
            processed_output
        ]
    )

    # Connect Drawing Button
    sketch_button.click(
        fn=predict_character,
        inputs=sketch_input,
        outputs=[
            prediction_output,
            processed_output
        ]
    )


# ==========================================
# 5. Launch Application
# ==========================================

if __name__ == "__main__":

    demo.launch()
