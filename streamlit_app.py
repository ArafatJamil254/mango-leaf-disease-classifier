"""Mango leaf classifier: Streamlit demo.

Run from the repository root: streamlit run streamlit_app.py
Upload a photo or choose a sample; prediction is automatic.
"""
import hashlib
import io
import math
import sys
import traceback
from html import escape
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

# The public app still uses the old 64px predictor. Use the approved Round 3
# checkpoint by default. Set to "legacy" only for a UI-only update of that app.
# There is deliberately no automatic fallback to a different model.
MODEL_VERSION = "legacy"

if MODEL_VERSION == "v3":
    import torch
    from torch import nn
    from torchvision import transforms
    from torchvision.models import resnet18

    WEIGHTS = BASE / "model" / "mango_resnet18_224_v3_best.pth"
    # From the Round 3 / crop-inference notebooks, not the old 64px helper.
    CLASSES = ["Anthracnose", "Bacterial_Canker", "Die_Back", "Gall_Midge", "Healthy"]
    META = {
        "architecture": "resnet18",
        "classes": CLASSES,
        "image_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "resize": "letterbox_bilinear",
        "padding_rgb": [124, 116, 104],
    }

    class Letterbox:
        def __init__(self, size, padding):
            self.size = size
            self.padding = tuple(padding)

        def __call__(self, img):
            fitted = ImageOps.contain(
                img, (self.size, self.size), Image.Resampling.BILINEAR
            )
            canvas = Image.new("RGB", (self.size, self.size), self.padding)
            canvas.paste(fitted, ((self.size - fitted.width) // 2,
                                  (self.size - fitted.height) // 2))
            return canvas

    PREPROCESS = transforms.Compose([
        Letterbox(META["image_size"], META["padding_rgb"]),
        transforms.ToTensor(),
        transforms.Normalize(META["mean"], META["std"]),
    ])

    def validate_metadata(checkpoint):
        if not isinstance(checkpoint, dict):
            raise ValueError("Use the full Round 3 checkpoint, including metadata.")
        for key, expected in META.items():
            got = checkpoint.get(key)
            if isinstance(expected, list):
                valid = isinstance(got, (list, tuple)) and list(got) == expected
            else:
                valid = got == expected
            if not valid:
                raise ValueError(f"Checkpoint metadata mismatch: {key}")
        if not isinstance(checkpoint.get("state_dict"), dict):
            raise ValueError("Checkpoint state_dict is missing.")

    def load_model():
        # Restore the complete trained network, without downloading ImageNet weights.
        checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        validate_metadata(checkpoint)
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        for name, tensor in model.state_dict().items():
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite checkpoint tensor: {name}")
        model.requires_grad_(False).eval()
        return model, CLASSES.copy()

    @torch.inference_mode()
    def predict_image(model, classes, image):
        # image has already been EXIF-oriented and converted to RGB in decode_photo.
        # Full image only: same deterministic preprocessing as Round 3 evaluation.
        if list(classes) != CLASSES:
            raise ValueError("Unexpected class order.")
        tensor = PREPROCESS(image).unsqueeze(0)
        logits = model(tensor)
        if tuple(logits.shape) != (1, len(CLASSES)) or not torch.isfinite(logits).all():
            raise ValueError("Invalid model output.")
        probabilities = logits.softmax(dim=1)[0]
        return sorted(zip(classes, map(float, probabilities)),
                      key=lambda item: item[1], reverse=True)

    LIMITATION = (
        "Round 3 correctly classified only 6 of 23 online field photos (26%). "
        "Centre-50 cropping gave 7 of 23 on the same photos; that is not a "
        "meaningful or independently confirmed improvement. Full-image inference "
        "is used here. This is a learning prototype, not a disease diagnosis tool."
    )
elif MODEL_VERSION == "legacy":
    # Unmodified prediction functions from the public repository.
    from model.predict import WEIGHTS, load_model, predict_image

    LIMITATION = (
        "The older model correctly classified 6 of 12 held-out web photos. "
        "This is a learning prototype, not a disease diagnosis tool. "
        "The Round 3 results are recorded separately in the experiment diary."
    )
else:
    raise ValueError("MODEL_VERSION must be 'v3' or 'legacy'.")

SAMPLES = [
    ("Try diseased leaf", "diseased-leaf.jpg"),
    ("Try healthy leaf", "healthy-leaf.jpg"),
]

CSS = """
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background: #ffffff;
}
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 1080px;
    padding-top: 3.5rem;
    padding-bottom: 2.5rem;
    padding-left: 2rem;
    padding-right: 2rem;
}
h1 { font-size: 2rem !important; font-weight: 650; letter-spacing: -0.025em; }
h3 { font-size: 1.15rem !important; font-weight: 600; }
[data-testid="stFileUploaderDropzone"] {
    background: #f8f9f8; border: 1px solid #dce1dd; border-radius: 6px;
}
[data-testid="stFileUploaderDropzone"] button {
    background: #3d6b4f; border: 1px solid #3d6b4f;
    color: #ffffff; border-radius: 5px; box-shadow: none;
}
[data-testid="stFileUploaderDropzone"] button:not(:disabled):hover {
    background: #315740; border-color: #315740; color: #ffffff;
}
[data-testid="stButton"] button {
    background: #ffffff; border: 1px solid #d5dbd6;
    color: #29332d; border-radius: 5px; box-shadow: none;
}
[data-testid="stButton"] button:not(:disabled):hover {
    border-color: #3d6b4f; color: #3d6b4f;
}
[data-testid="stButton"] button:focus-visible,
[data-testid="stFileUploaderDropzone"] button:focus-visible {
    outline: 2px solid #3d6b4f; outline-offset: 3px;
}
[data-testid="stImage"] img { border-radius: 4px; border: 1px solid #e3e6e3; }
.result-summary { padding: 0.15rem 0 1.1rem; }
.result-label { color: #606761; font-size: 0.85rem; margin-bottom: 0.25rem; }
.result-name {
    color: #222822; font-size: 1.55rem; line-height: 1.3;
    font-weight: 650; margin-bottom: 0.35rem; overflow-wrap: anywhere;
}
.result-confidence { color: #343b35; font-size: 0.98rem; }
.score-list { border-top: 1px solid #e2e6e2; margin-top: 0.25rem; padding-top: 0.5rem; }
.score-title { color: #343b35; font-size: 0.9rem; font-weight: 600; margin: 0.35rem 0 0.65rem; }
.score-row {
    display: grid; grid-template-columns: minmax(112px, 1.35fr) minmax(36px, 1fr) 3.5rem;
    align-items: center; gap: 0.6rem; padding: 0.5rem 0;
    font-size: 0.88rem; color: #303630;
}
.score-class { overflow-wrap: anywhere; }
.score-track { height: 6px; background: #e9ece9; border-radius: 2px; overflow: hidden; }
.score-fill { height: 100%; background: #adb9ad; border-radius: 2px; display: block; }
.score-fill.top { background: #3d6b4f; }
.score-pct { text-align: right; font-variant-numeric: tabular-nums; }
.limit-note { color: #515a52; font-size: 0.88rem; line-height: 1.55; }
@media (max-width: 740px) {
    .block-container, [data-testid="stMainBlockContainer"] {
        padding-left: 1rem; padding-right: 1rem; padding-top: 2.8rem;
    }
    h1 { font-size: 1.65rem !important; }
    [data-testid="stHorizontalBlock"] { flex-direction: column !important; gap: 1.25rem !important; }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        width: 100% !important; min-width: 0 !important; flex: 1 1 auto !important;
    }
    .score-row { grid-template-columns: minmax(102px, 1.4fr) minmax(24px, 1fr) 3.2rem; gap: 0.4rem; }
}
</style>
"""


def decode_photo(data):
    with Image.open(io.BytesIO(data)) as source:
        # The older helper did not apply EXIF orientation. Preserve its behavior.
        image = ImageOps.exif_transpose(source) if MODEL_VERSION == "v3" else source
        image = image.convert("RGB")
        image.load()
    return image


def set_photo(data, name):
    st.session_state.img_bytes = data
    st.session_state.img_key = hashlib.sha256(data).hexdigest()
    st.session_state.img_name = name
    st.session_state.sample_error = None


def pick_sample(filename):
    try:
        data = (BASE / "samples" / filename).read_bytes()
        set_photo(data, filename)
    except OSError:
        traceback.print_exc()
        st.session_state.sample_error = "That sample photo is not available. Try uploading a photo."


def accept_upload(uploaded):
    # A selected sample must not be replaced by the previous upload on rerun.
    if uploaded is not None:
        data = uploaded.getvalue()
        key = hashlib.sha256(data).hexdigest()
        if key != st.session_state.get("last_upload_key"):
            st.session_state.last_upload_key = key
            set_photo(data, uploaded.name)
    else:
        # Allow the same file to be selected again after clearing the uploader.
        st.session_state.last_upload_key = None


def weight_signature():
    info = WEIGHTS.stat()
    return (MODEL_VERSION, str(WEIGHTS), info.st_mtime_ns, info.st_size)


@st.cache_resource
def get_model(signature):
    """Cache one model per checkpoint version; never cache a failed load."""
    return load_model()


def validate_scores(scores, classes):
    if len(scores) != len(classes) or set(name for name, _ in scores) != set(classes):
        raise ValueError("Model did not return all classes.")
    probs = [p for _, p in scores]
    if (any(not math.isfinite(p) or not 0 <= p <= 1 for p in probs)
            or not math.isclose(sum(probs), 1.0, abs_tol=1e-5)
            or any(a < b for a, b in zip(probs, probs[1:]))):
        raise ValueError("Invalid class probabilities.")


def predict_current(signature):
    """Predict once per photo and checkpoint, preserving the original workflow."""
    state = st.session_state
    key = (signature, state.img_key)
    if state.get("pred_key") == key:
        return
    # Clear old results before decoding a different photo, even on failure.
    state.image = None
    state.scores = None
    state.pred_error = None
    try:
        state.image = decode_photo(state.img_bytes)
    except (OSError, ValueError, Image.DecompressionBombError):
        traceback.print_exc()
        state.pred_error = "Could not read this image. Choose a valid JPG or PNG."
    else:
        try:
            model, classes = get_model(signature)
            scores = predict_image(model, classes, state.image)
            validate_scores(scores, classes)
            state.scores = scores
        except Exception:
            traceback.print_exc()
            state.pred_error = "Could not load the model or make a prediction. Check the checkpoint and server log, then try again."
    state.pred_key = key


def retry_prediction():
    st.session_state.pred_key = None


def result_html(scores):
    best, confidence = scores[0]
    name = escape(best.replace("_", " "))
    rows = []
    for i, (label, probability) in enumerate(scores):
        label = escape(label.replace("_", " "))
        pct = probability * 100
        fill_class = "score-fill top" if i == 0 else "score-fill"
        rows.append(
            f'<div class="score-row"><span class="score-class">{label}</span>'
            f'<span class="score-track" aria-hidden="true"><i class="{fill_class}" '
            f'style="width:{pct:.6f}%"></i></span>'
            f'<span class="score-pct">{pct:.1f}%</span></div>'
        )
    return (
        '<div class="result-summary"><div class="result-label">Most likely class</div>'
        f'<div class="result-name">{name}</div>'
        f'<div class="result-confidence">{confidence * 100:.1f}% model confidence</div></div>'
        '<div class="score-list"><div class="score-title">All class probabilities</div>'
        + "".join(rows) + '</div>'
    )


def render_app():
    st.set_page_config(page_title="Mango Leaf Disease Classifier", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Mango Leaf Disease Classifier")
    st.write("Upload a clear photo of a mango leaf to see the model's prediction.")
    st.divider()

    if not WEIGHTS.is_file():
        st.warning(f"Model file not found: model/{WEIGHTS.name}. Add the correct checkpoint to enable predictions.")
        st.markdown(f'<p class="limit-note">{escape(LIMITATION)}</p>', unsafe_allow_html=True)
        st.stop()

    signature = weight_signature()
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("### Leaf photo")
        st.caption("JPG or PNG. A close-up of one leaf works best.")
        uploaded = st.file_uploader("Choose a leaf photo", type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed")
        st.caption("The result appears automatically after upload.")
        st.caption("Or try a sample:")
        for label, filename in SAMPLES:
            st.button(label, key=filename, use_container_width=True,
                      on_click=pick_sample, args=(filename,))
        if st.session_state.get("sample_error"):
            st.error(st.session_state.sample_error)
        accept_upload(uploaded)
        preview = st.empty()

    with right:
        st.markdown("### Result")
        if st.session_state.get("img_bytes") is None:
            st.caption("Choose a photo to see the result.")
        else:
            with st.spinner("Checking the leaf..."):
                predict_current(signature)
            if st.session_state.image is not None:
                # Resize the preview only, never the model input.
                display = st.session_state.image.copy()
                display.thumbnail((600, 600), Image.Resampling.BILINEAR)
                preview.image(display, caption=st.session_state.get("img_name"),
                              use_column_width=True)
            if st.session_state.get("pred_error"):
                st.error(st.session_state.pred_error)
                st.button("Try again", on_click=retry_prediction)
            else:
                st.markdown(result_html(st.session_state.scores), unsafe_allow_html=True)
                st.caption("Model confidence is not a guarantee that the prediction is correct.")

    st.divider()
    st.markdown(f'<p class="limit-note">{escape(LIMITATION)}</p>', unsafe_allow_html=True)
    st.caption("Built by MD. Arafat Jamil · [Source code on GitHub](https://github.com/ArafatJamil254/mango-leaf-disease-classifier)")


if __name__ == "__main__":
    render_app()
