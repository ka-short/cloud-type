import streamlit as st
import numpy as np
from PIL import Image
import os
import pandas as pd


try:
    import tflite_runtime.interpreter as tflite
    Interpreter = tflite.Interpreter
except Exception:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter


APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "best_tl_model.tflite")
LABELS_PATH = os.path.join(APP_DIR, "labels.txt")

st.set_page_config(page_title="Cloud Classifier", page_icon="☁️", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1200px;}
      .title {font-size: 2.2rem; font-weight: 850; margin-bottom: 0.2rem;}
      .sub {color: #6b7280; margin-top: 0; margin-bottom: 1.2rem;}
      .card {
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 18px;
        padding: 16px 18px;
        background: rgba(255,255,255,0.85);
        box-shadow: 0 10px 28px rgba(0,0,0,0.06);
      }
      .pill {
        display:inline-block;
        padding: 6px 10px;
        border-radius: 999px;
        border: 1px solid rgba(0,0,0,0.08);
        font-size: 0.85rem;
        margin-right: 8px;
        background: rgba(0,0,0,0.02);
      }
      .muted {color:#6b7280;}
    </style>
    """,
    unsafe_allow_html=True
)

@st.cache_resource
def load_interpreter(model_path: str):
    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter

@st.cache_data
def load_labels(labels_path: str):
    with open(labels_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def softmax(x: np.ndarray):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)

def preprocess(img: Image.Image, input_shape):
    # input_shape typically (1, H, W, C)
    _, h, w, c = input_shape
    img = img.convert("RGB").resize((w, h))
    arr = np.array(img).astype(np.float32)

    if c == 1:
        arr = np.mean(arr, axis=2, keepdims=True)

    arr = arr / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def predict(interpreter, img: Image.Image):
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    x = preprocess(img, input_details["shape"])

    x = x.astype(input_details["dtype"])

    interpreter.set_tensor(input_details["index"], x)
    interpreter.invoke()

    y = interpreter.get_tensor(output_details["index"])[0].astype(np.float32)
    probs = softmax(y)  
    return probs


st.markdown('<div class="title">☁️ Cloud Type Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Upload an image → TFLite inference → top predictions + confidence.</div>', unsafe_allow_html=True)

# Existence checks
if not os.path.exists(MODEL_PATH):
    st.error("❌ Missing model file: best_tl_model.tflite (put it next to app.py)")
    st.stop()
if not os.path.exists(LABELS_PATH):
    st.error("❌ Missing labels file: labels.txt (put it next to app.py)")
    st.stop()

interpreter = load_interpreter(MODEL_PATH)
labels = load_labels(LABELS_PATH)

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Upload image")
    uploaded = st.file_uploader("PNG / JPG / JPEG", type=["png", "jpg", "jpeg"])

    st.markdown(
        """
        <span class="pill">Resize: model input</span>
        <span class="pill">RGB</span>
        <span class="pill">Normalize: /255</span>
        """,
        unsafe_allow_html=True
    )
    st.markdown('<p class="muted">Tip: Use a clear sky/cloud photo for best confidence.</p>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Model info")

    in0 = interpreter.get_input_details()[0]
    out0 = interpreter.get_output_details()[0]

    st.write("**Model:** best_tl_model.tflite")
    st.write("**Input shape:**", tuple(in0["shape"]))
    st.write("**Input dtype:**", str(in0["dtype"]))
    st.write("**Output shape:**", tuple(out0["shape"]))
    st.write("**# Labels:**", len(labels))
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

if uploaded is None:
    st.info("Upload an image to run prediction.")
    st.stop()

img = Image.open(uploaded)

c1, c2 = st.columns([1, 1], gap="large")

with c1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Preview")
    st.image(img)
    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Prediction")

    probs = predict(interpreter, img)

    # Label check
    if len(labels) != len(probs):
        st.warning(
            f"labels.txt has {len(labels)} labels but model outputs {len(probs)} values. "
            "Your label order/size may be mismatched."
        )
        labels_used = [f"class_{i}" for i in range(len(probs))]
    else:
        labels_used = labels

    top_k = min(5, len(probs))
    order = np.argsort(probs)[::-1]
    top_idx = order[:top_k]

    best_label = labels_used[top_idx[0]]
    best_conf = float(probs[top_idx[0]])

    st.metric("Top Prediction", best_label, f"{best_conf*100:.2f}%")

    chart_labels = [labels_used[i] for i in top_idx]
    chart_vals = [float(probs[i]) for i in top_idx]

    chart_df = pd.DataFrame({"confidence": chart_vals}, index=chart_labels)
    st.bar_chart(chart_df)

    with st.expander("Show all probabilities"):
        rows = sorted([(labels_used[i], float(probs[i])) for i in range(len(probs))],
                      key=lambda x: x[1], reverse=True)
        st.dataframe(rows)

    st.markdown("</div>", unsafe_allow_html=True)

st.caption("If confidence looks off, your preprocessing might differ from training (e.g., EfficientNet preprocess_input). Tell me your training preprocess and I’ll match it exactly.")