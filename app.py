import os
os.environ["KERAS_BACKEND"] = "torch"

import json
from pathlib import Path
import gradio as gr
import keras
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
model = keras.models.load_model(BASE_DIR / "models" / "arabic_ocr_cnn.keras")
with open(BASE_DIR / "models" / "class_names.json", "r", encoding="utf-8") as f:
    class_names = json.load(f)


def predict_character(image_path):
    if not image_path:
        raise gr.Error("Please upload a character.")

    # Exact same preprocessing as the notebook
    img = keras.utils.load_img(
        image_path,
        color_mode="grayscale",
        target_size=(32, 32),
        interpolation="lanczos",
    )
    inverted = (255.0 - keras.utils.img_to_array(img)) / 255.0
    model_input = np.expand_dims(inverted, axis=0)  # (1, 32, 32, 1)

    probs = model.predict(model_input, verbose=0)[0]
    top_indices = np.argsort(probs)[-3:][::-1]
    results = {class_names[i]: float(probs[i]) for i in top_indices}
    preview = (inverted[:, :, 0] * 255).astype(np.uint8)
    return results, preview


with gr.Blocks(title="Arabic Character Recognition") as app:
    gr.Markdown("# Arabic Character Recognition\nUpload a handwritten Arabic character image.")
    with gr.Row():
        with gr.Column():
            upload_input = gr.Image(label="Upload Character Image", type="filepath")
            upload_button = gr.Button("Recognize Character", variant="primary")
        with gr.Column():
            prediction_output = gr.Label(label="Top 3 Predictions", num_top_classes=3)
            processed_output = gr.Image(label="Preprocessed Image (32x32)")

    upload_button.click(
        fn=predict_character,
        inputs=upload_input,
        outputs=[prediction_output, processed_output],
    )

if __name__ == "__main__":
    app.launch()