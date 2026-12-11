
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from datetime import datetime

from src.config import MODEL_DIR, IMAGE_SIZE, CLASS_NAMES


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Damaged Package Detection | AI Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #172554;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #1e293b;
}

.info-card {
    background-color: #f1f5f9;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    margin-bottom: 12px;
}

.result-card {
    padding: 22px;
    border-radius: 12px;
    margin-top: 15px;
}

.damaged {
    background-color: #fee2e2;
    border: 1px solid #fca5a5;
}

.intact {
    background-color: #dcfce7;
    border: 1px solid #86efac;
}

.result-label {
    font-size: 25px;
    font-weight: 800;
}

.footer {
    color: #94a3b8;
    font-size: 13px;
    text-align: center;
    margin-top: 50px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

models = {
    "CNN": "cnn_model.keras",
    "MobileNetV2": "mobilenetv2_model.keras"
}

available = {
    name: filename
    for name, filename in models.items()
    if (MODEL_DIR / filename).exists()
}

if not available:
    st.error("No trained models found. Please run run_all.py first.")
    st.stop()


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "prediction" not in st.session_state:
    st.session_state.prediction = None


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("📦 Package AI")

    st.write("AI-powered package condition classification.")

    st.divider()

    st.subheader("Model Selection")

    choice = st.selectbox(
        "Choose a trained model",
        list(available.keys())
    )

    st.divider()

    st.subheader("Project Information")

    st.write("**Task:** Image Classification")
    st.write("**Classes:** Damaged / Intact")
    st.write("**Framework:** TensorFlow")
    st.write("**Interface:** Streamlit")

    st.divider()

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.session_state.prediction = None
        st.rerun()


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">📦 Damaged Package Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered detection of damaged and intact packages using deep learning.</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# DASHBOARD METRICS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Available Models", len(available))

with col2:
    st.metric("Classification Classes", 2)

with col3:
    st.metric("Total Predictions", len(st.session_state.history))


st.divider()


# --------------------------------------------------
# IMAGE UPLOAD SECTION
# --------------------------------------------------

st.markdown(
    '<div class="section-title">🔍 Package Image Analysis</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1, 1], gap="large")

with left:

    st.subheader("Upload Package Image")

    uploaded = st.file_uploader(
        "Upload a JPG, JPEG, PNG or WEBP image",
        type=["jpg", "jpeg", "png", "webp", "bmp"]
    )

    st.info(f"Selected model: {choice}")

    predict_button = st.button(
        "🚀 Analyze Package",
        type="primary",
        use_container_width=True,
        disabled=uploaded is None
    )

with right:

    st.subheader("Image Preview")

    if uploaded is not None:

        image = Image.open(uploaded).convert("RGB")

        st.image(
            image,
            caption="Uploaded Package Image",
            use_container_width=True
        )

    else:
        st.info("Your uploaded package image will appear here.")


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if predict_button and uploaded is not None:

    try:

        with st.spinner("Analyzing package image..."):

            filename = available[choice]

            model = load_model(str(MODEL_DIR / filename))

            arr = np.asarray(
                image.resize(IMAGE_SIZE),
                dtype=np.float32
            )[None, ...]

            probs = model.predict(arr, verbose=0)[0]

            idx = int(np.argmax(probs))

            label = CLASS_NAMES[idx].upper()

            confidence = float(probs[idx]) * 100

            damaged_idx = CLASS_NAMES.index("damaged")
            intact_idx = CLASS_NAMES.index("intact")

            damaged_prob = float(probs[damaged_idx]) * 100
            intact_prob = float(probs[intact_idx]) * 100

            result = {
                "image": uploaded.name,
                "model": choice,
                "prediction": label,
                "confidence": confidence,
                "damaged": damaged_prob,
                "intact": intact_prob,
                "time": datetime.now().strftime("%H:%M:%S")
            }

            st.session_state.prediction = result
            st.session_state.history.insert(0, result)

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# RESULTS SECTION
# --------------------------------------------------

if st.session_state.prediction is not None:

    result = st.session_state.prediction

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Prediction Results</div>',
        unsafe_allow_html=True
    )

    if result["prediction"] == "DAMAGED":

        st.markdown(
            f"""
            <div class="result-card damaged">
                <div class="result-label">⚠️ DAMAGED PACKAGE</div>
                <p>The model classified this package as damaged.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f"""
            <div class="result-card intact">
                <div class="result-label">✅ INTACT PACKAGE</div>
                <p>The model classified this package as intact.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Predicted Class",
            result["prediction"]
        )

    with c2:
        st.metric(
            "Confidence",
            f'{result["confidence"]:.2f}%'
        )

    with c3:
        st.metric(
            "Model Used",
            result["model"]
        )

    st.subheader("Class Probability Distribution")

    st.write(f'Damaged: {result["damaged"]:.2f}%')
    st.progress(result["damaged"] / 100)

    st.write(f'Intact: {result["intact"]:.2f}%')
    st.progress(result["intact"] / 100)

    st.caption(
        "Confidence represents the model's predicted probability, "
        "not a guarantee of actual package condition."
    )


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-title">📋 Recent Prediction History</div>',
    unsafe_allow_html=True
)

if st.session_state.history:

    for item in st.session_state.history[:10]:

        st.write(
            f'**{item["image"]}** | '
            f'{item["prediction"]} | '
            f'{item["confidence"]:.2f}% | '
            f'{item["model"]} | '
            f'{item["time"]}'
        )

else:

    st.info("No predictions yet. Upload an image to get started.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        Damaged Package Detection | Deep Learning Project<br>
        Educational prototype only. Confirm important package-condition
        decisions manually.
    </div>
    """,
    unsafe_allow_html=True
)
