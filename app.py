# app.py
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)
model = tf.keras.models.load_model("pneumonia_model.h5")

def preprocess_image(image):
    # Convert to RGB
    image = image.convert("RGB")
    # Resize to model input size
    image = image.resize((150, 150))
    img_array = np.array(image) / 255.0
    return np.expand_dims(img_array, axis=0)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file uploaded"
    
    file = request.files["file"]
    if file.filename == "":
        return "No file selected"
    
    image = Image.open(file.stream)
    processed_image = preprocess_image(image)
    
    prediction = model.predict(processed_image)[0][0]
    result = "Pneumonia" if prediction > 0.5 else "Normal"
    
    return render_template("result.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
