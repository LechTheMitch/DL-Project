
import os
os.environ["KERAS_BACKEND"] = "torch"

import json
import numpy as np
import gradio as gr
import keras

from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "arabic_ocr_cnn.keras"
CLASSES_PATH = BASE_DIR / "models" / "class_names.json"

model = keras.models.load_model(MODEL_PATH)

with open(CLASSES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

def preprocess_image(image):

    if image is None:
        raise gr.Error("Please upload a character.")

    if isinstance(image, dict):

        image = image.get("composite")

        if image is None:
            raise gr.Error("Could not read the drawn character.")

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.array(image))

    image = image.convert("L")

    image = image.resize(
        (32, 32),
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = 255.0 - image_array
    image_array = image_array / 255.0
    model_input = image_array[np.newaxis, ..., np.newaxis]
    preview_array = (image_array * 255).astype(np.uint8)
    preview = Image.fromarray(preview_array)
    preview = preview.resize(
        (256, 256),
        Image.Resampling.NEAREST
    )

    return model_input, preview

def predict_character(image):

    model_input, preview = preprocess_image(image)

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


with gr.Blocks(title="Arabic Character Recognition") as app:

    gr.Markdown(
        """
        # Arabic Character Recognition

        Recognize handwritten Arabic characters using our CNN model.

        Upload an image to get predictions.
        """
    )

    with gr.Row():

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

        with gr.Column():

            prediction_output = gr.Label(
                label="Top 3 Predictions",
                num_top_classes=3
            )

            processed_output = gr.Image(
                label="Preprocessed Image",
                type="pil"
            )

    upload_button.click(
        fn=predict_character,
        inputs=upload_input,
        outputs=[
            prediction_output,
            processed_output
        ]
    )

if __name__ == "__main__":
    app.launch()
