"""
app.py
Web app for the COVID-19 CT Scan Classifier by Bimar Health AI (Flask).
Run locally:  python app.py   then open http://127.0.0.1:5002
"""
import os
from pathlib import Path

from flask import Flask, render_template, request, jsonify
from PIL import Image, UnidentifiedImageError

import ct_engine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024   # 8 MB upload limit

SAMPLES_DIR = Path(__file__).resolve().parent / "static" / "samples"
SAMPLES = {"normal": "normal.jpg", "covid": "covid.jpg", "noninformative": "noninformative.jpg"}
ALLOWED = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    sample = request.form.get("sample")
    try:
        if sample:
            if sample not in SAMPLES:
                return jsonify(error="Unknown sample."), 400
            image = Image.open(SAMPLES_DIR / SAMPLES[sample])
        else:
            file = request.files.get("image")
            if file is None or file.filename == "":
                return jsonify(error="Please choose an image first."), 400
            if Path(file.filename).suffix.lower() not in ALLOWED:
                return jsonify(error="Please upload a PNG, JPG, BMP or TIFF image."), 400
            image = Image.open(file.stream)
        return jsonify(ct_engine.analyze(image))
    except UnidentifiedImageError:
        return jsonify(error="That file could not be read as an image."), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="That image is larger than 8 MB."), 413


@app.route("/health")
def health():
    return "ok"


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5002)), debug=False)
