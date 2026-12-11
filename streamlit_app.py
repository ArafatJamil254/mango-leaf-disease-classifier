"""Mango leaf disease classifier, Streamlit version.

Same model and prediction code as the Flask app (model/predict.py),
just a different front end so it can run on Streamlit Community Cloud,
which gives 1 GB RAM on the free plan — more than Render's 512 MB.

Upload a leaf photo (or try a sample) and the result appears on its
own, no button to press.

Run locally with: streamlit run streamlit_app.py
"""

import base64
import hashlib
import io
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from PIL import Image

from model.predict import WEIGHTS, load_model, predict_image

BASE = Path(__file__).resolve().parent

# sample leaves in samples/ so visitors can try the demo without
# having a mango leaf photo ready
SAMPLES = [
    ("Try: diseased leaf", "diseased-leaf.jpg"),
    ("Try: healthy leaf", "healthy-leaf.jpg"),
]

CSS = """
<style>
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 720px; padding-top: 0; padding-bottom: 2rem;
}
[data-testid="stHeader"] { background: transparent; }
.app-header {
    background: #3d6b4f; color: #fff;
    width: 100vw; margin-left: calc(50% - 50vw);
    padding: 30px 20px 24px; margin-bottom: 22px;
}
.app-header .inner { max-width: 720px; margin: 0 auto; padding: 0 4px; }
.app-header h1 { font-size: 26px; font-weight: 650; margin: 0; color: #fff; }
.app-header p { margin: 6px 0 0; font-size: 15px; color: #dce8df; max-width: 560px; }
.badges { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.badge {
    font-size: 12.5px; background: rgba(255,255,255,.14);
    border: 1px solid rgba(255,255,255,.35); color: #fff;
    padding: 3px 10px; border-radius: 999px;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff; border-radius: 10px;
}
[data-testid="stButton"] > button {
    border: 1.5px solid #b9c4bb; color: #3d6b4f; background: #fff;
    border-radius: 8px; font-weight: 550; padding: 10px 8px;
}
[data-testid="stButton"] > button:hover {
    border-color: #3d6b4f; color: #3d6b4f;
}
.result { animation: fadeUp .45s ease both; }
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: none; }
}
.result-top { display: flex; gap: 16px; align-items: flex-start; }
.result-top img {
    width: 46%; border-radius: 8px; border: 1px solid #e2e5e0;
    display: block;
}
.verdict { flex: 1; }
.verdict .label {
    font-size: 13px; color: #777;
    text-transform: uppercase; letter-spacing: .6px;
}
.verdict .name {
    font-size: 24px; font-weight: 700; color: #2e523c; margin: 2px 0;
}
.verdict .conf { font-size: 15px; color: #444; }
.scores { margin-top: 16px; }
.score-row {
    display: flex; align-items: center; gap: 10px;
    font-size: 13.5px; margin: 7px 0;
}
.score-row .cls { width: 130px; color: #444; }
.bar {
    flex: 1; height: 8px; background: #ecefec;
    border-radius: 99px; overflow: hidden;
}
.bar i {
    display: block; height: 100%; background: #7fa98c;
    border-radius: 99px; animation: grow .9s ease both;
}
.bar i.top { background: #3d6b4f; }
@keyframes grow { from { width: 0; } to { width: var(--w); } }
.score-row .pct { width: 48px; text-align: right; }
.note { font-size: 13.5px; color: #666; }
.app-footer {
    text-align: center; font-size: 13px; color: #888; padding-top: 6px;
}
.app-footer a { color: #3d6b4f; }
@media (max-width: 560px) {
    .app-header h1 { font-size: 22px; }
    .result-top { flex-direction: column; }
    .result-top img { width: 100%; }
}
</style>
"""

st.set_page_config(page_title="Mango Leaf Disease Classifier",
                   layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    """
    <div class="app-header"><div class="inner">
      <h1>Mango Leaf Disease Classifier</h1>
      <p>Upload a photo of a mango leaf and the model tells you
      which disease it has — or whether it is healthy.</p>
      <div class="badges">
        <span class="badge">5 classes</span>
        <span class="badge">3,000 training images</span>
        <span class="badge">97.3% validation accuracy</span>
      </div>
    </div></div>
    """,
    unsafe_allow_html=True,
)

if not WEIGHTS.is_file():
    st.warning("The model file (model/mango_resnet_v2.pth) is not "
               "here yet, so predictions will not work until it is "
               "added.")
    st.stop()


@st.cache_resource
def get_model():
    """Load the model once and keep it for every visitor."""
    return load_model()


def pick_sample(filename):
    data = (BASE / "samples" / filename).read_bytes()
    st.session_state.img_bytes = data
    st.session_state.img_key = hashlib.md5(data).hexdigest()


with st.container(border=True):
    st.markdown("**Leaf photo**")
    st.caption("JPG or PNG. A close, clear photo of one leaf works best.")
    cols = st.columns(len(SAMPLES))
    for col, (label, filename) in zip(cols, SAMPLES):
        col.button(label, use_container_width=True,
                   on_click=pick_sample, args=(filename,))
    uploaded = st.file_uploader(
        "Choose a leaf photo", type=["jpg", "jpeg", "png"],
        help="The result appears automatically — no button to press.")

# a fresh upload becomes the current photo
if uploaded is not None:
    data = uploaded.getvalue()
    key = hashlib.md5(data).hexdigest()
    if key != st.session_state.get("last_upload_key"):
        st.session_state.last_upload_key = key
        st.session_state.img_bytes = data
        st.session_state.img_key = key

img_bytes = st.session_state.get("img_bytes")
if img_bytes:
    # predict once per photo, then reuse the scores on reruns
    if st.session_state.get("pred_key") != st.session_state.img_key:
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        st.session_state.image = image
        with st.spinner("Looking at the leaf..."):
            try:
                model, classes = get_model()
                st.session_state.scores = predict_image(
                    model, classes, image)
                st.session_state.pred_error = None
            except Exception:
                # keep the real error in the server log
                traceback.print_exc()
                st.session_state.scores = None
                st.session_state.pred_error = (
                    "Something went wrong loading the model. "
                    "Try again in a moment.")
        st.session_state.pred_key = st.session_state.img_key

    with st.container(border=True):
        st.markdown("**Result**")
        if st.session_state.get("pred_error"):
            st.write(st.session_state.pred_error)
        else:
            scores = st.session_state.scores
            best, confidence = scores[0]
            display = st.session_state.image.copy()
            if display.width > 600:
                display = display.resize(
                    (600, round(display.height * 600 / display.width)))
            buf = io.BytesIO()
            display.save(buf, "JPEG", quality=85)
            img64 = base64.b64encode(buf.getvalue()).decode()
            rows = "".join(
                f'<div class="score-row">'
                f'<span class="cls">{name.replace("_", " ")}</span>'
                f'<span class="bar"><i class="{"top" if i == 0 else ""}" '
                f'style="--w:{max(prob * 100, 0.8):.1f}%"></i></span>'
                f'<span class="pct">{prob * 100:.1f}%</span></div>'
                for i, (name, prob) in enumerate(scores))
            st.markdown(
                f'<div class="result"><div class="result-top">'
                f'<img src="data:image/jpeg;base64,{img64}">'
                f'<div class="verdict">'
                f'<div class="label">Most likely</div>'
                f'<div class="name">{best.replace("_", " ")}</div>'
                f'<div class="conf">{confidence * 100:.1f}% confidence</div>'
                f'</div></div>'
                f'<div class="scores">{rows}</div></div>',
                unsafe_allow_html=True,
            )

with st.container(border=True):
    st.markdown(
        '<p class="note">Honest note: the model was trained on '
        'dataset photos, so real photos taken in the field are '
        'harder for it. On held-out real photos it got 6 of 12 '
        'right. Treat the answer as a hint, not a diagnosis.</p>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="app-footer">Built by MD. Arafat Jamil · '
    '<a href="https://github.com/ArafatJamil254/mango-leaf-disease-classifier">'
    'Source code on GitHub</a></div>',
    unsafe_allow_html=True,
)
