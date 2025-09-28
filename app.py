from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)


model = tf.keras.models.load_model("color_cnn.h5")


color_names = ['Black', 'Blue', 'Brown', 'Green', 'Violet', 'White', 'Orange', 'Red', 'Yellow']


color_info = {
    "Red": "Red is formed by long-wavelength light (~620–750 nm). RGB: (255,0,0).",
    "Blue": "Blue is formed by short-wavelength light (~450–495 nm). RGB: (0,0,255).",
    "Green": "Green is formed by medium-wavelength light (~495–570 nm). RGB: (0,255,0).",
    "Yellow": "Yellow is formed by mixing red and green light. RGB: (255,255,0).",
    "Orange": "Orange is between red and yellow (~590–620 nm). RGB: (255,165,0).",
    "Violet": "Violet is the shortest visible wavelength (~380–450 nm). RGB: (148,0,211).",
    "Black": "Black is the absence of visible light. RGB: (0,0,0).",
    "White": "White is formed by the combination of all visible wavelengths. RGB: (255,255,255).",
    "Brown": "Brown is a darkened form of orange/red with low brightness. RGB approx: (150,75,0)."
}

def predict_color(img_path):
  
    img = image.load_img(img_path, target_size=(28, 28))  
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    color_name = color_names[class_idx]
    explanation = color_info[color_name]

    return color_name, confidence, explanation


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        if file:
            filepath = os.path.join("static", file.filename)
            file.save(filepath)

            color_name, confidence, explanation = predict_color(filepath)

            return render_template(
                "result.html",
                filename=file.filename,
                color=color_name,
                confidence=round(confidence, 2),
                explanation=explanation
            )
    return render_template("index.html")


@app.route("/display/<filename>")
def display_image(filename):
    return f'<img src="/static/{filename}" width="300">'
    

if __name__ == "__main__":
    app.run(debug=True)
