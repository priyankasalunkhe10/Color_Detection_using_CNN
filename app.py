from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import cv2
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

model = load_model("color_cnn.h5")

color_names = ["red", "green", "blue", "yellow", "orange", "black", "white"]


@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # ---- CNN Prediction ----
    img = image.load_img(filepath, target_size=(28, 28))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    predicted_color = color_names[class_idx]

    # ---- OpenCV Dominant Colors ----
    img_cv = cv2.imread(filepath)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    img_cv = img_cv.reshape((-1, 3))

    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(img_cv)
    colors = kmeans.cluster_centers_.astype(int)

    
    hex_colors = ['#%02x%02x%02x' % tuple(c) for c in colors]

    return render_template("result.html",
                           filename=filename,
                           predicted_color=predicted_color,
                           hex_colors=hex_colors)


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return url_for('static', filename='uploads/' + filename)

if __name__ == "__main__":
    app.run(debug=True)
