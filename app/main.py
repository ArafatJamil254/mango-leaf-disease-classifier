"""Flask app. Home page plus upload a leaf photo and get a prediction.

Run with: python app/main.py
Then open http://127.0.0.1:5000 and upload a photo.
"""

import os
import secrets
import sys
from pathlib import Path

# running as `python app/main.py` does not put the project root on the
# path, so add it here to import the model package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flask import Flask, render_template, request
from PIL import Image

from model.predict import WEIGHTS, load_model, predict_image

BASE = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = BASE / "static" / "uploads"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}

app = Flask(__name__,
            template_folder=str(BASE / "templates"),
            static_folder=str(BASE / "static"))

_model = None
_classes = None


def get_model():
    """Load the weights once, then reuse them for every request."""
    global _model, _classes
    if _model is None:
        _model, _classes = load_model()
    return _model, _classes


@app.route("/")
def home():
    # the app still starts without weights, but say so plainly on the
    # home page instead of letting the first upload fail
    if not WEIGHTS.is_file():
        return render_template(
            "index.html",
            model_missing=("The model file is not here yet "
                           "(model/mango_resnet_colab.pth is missing), so "
                           "predictions will not work until it is "
                           "added or the model is trained."))
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("index.html")

    if "photo" not in request.files:
        return render_template("index.html", error="No file was chosen.")
    file = request.files["photo"]
    if file.filename == "":
        return render_template("index.html", error="No file was chosen.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        return render_template("index.html",
                               error="Please upload a .jpg or .png photo.")

    try:
        image = Image.open(file.stream).convert("RGB")
    except Exception:
        return render_template("index.html",
                               error="That file does not look like an image.")

    try:
        model, classes = get_model()
    except FileNotFoundError as e:
        return render_template("index.html", error=str(e))

    scores = predict_image(model, classes, image)
    best, confidence = scores[0]

    # save a copy so the result page can show the uploaded photo
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    saved_name = secrets.token_hex(6) + ext
    image.save(UPLOAD_FOLDER / saved_name)

    return render_template("result.html",
                           image_file=saved_name,
                           best=best,
                           confidence=confidence * 100,
                           scores=[(name, p * 100) for name, p in scores])


if __name__ == "__main__":
    # PORT comes from the host in production (Render, Docker, etc),
    # 5000 is the local default. Debug is off unless FLASK_DEBUG=1.
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
