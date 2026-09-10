import os

import streamlit as st

from predict_disease import (
    ModelNotTrainedError,
    load_class_names,
    load_trained_model,
    predict_disease,
)

CONFIDENCE_THRESHOLD = 0.60

# Page configuration
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Light editorial theme: warm off-white paper, near-black text, hairline
# rules instead of shadows, colour reserved for result states only.
st.markdown("""
    <style>
    .stApp {
        background-color: #F6F4F0;
        color: #1A1A1A;
    }
    .stApp * {
        box-shadow: none !important;
    }
    hr {
        border: none;
        border-top: 1px solid #D8D3CA;
        margin: 20px 0;
    }

    .main-title {
        font-size: 28px;
        font-weight: 500;
        color: #1A1A1A;
        margin-bottom: 2px;
    }
    .subtitle {
        font-size: 14px;
        color: #6B6560;
        margin-bottom: 24px;
    }

    .section-header {
        font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
        font-size: 11px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #6B6560;
        margin: 0 0 14px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid #D8D3CA;
    }

    .result-panel {
        border: 1px solid #D8D3CA;
        border-left-width: 3px;
        border-radius: 2px;
        padding: 16px 20px;
        margin: 4px 0 16px 0;
        background-color: transparent;
    }
    .result-panel.healthy { border-left-color: #2F6B3F; }
    .result-panel.healthy .result-title { color: #2F6B3F; }
    .result-panel.disease { border-left-color: #A33A2A; }
    .result-panel.disease .result-title { color: #A33A2A; }
    .result-panel.abstain { border-left-color: #8A6D1F; }
    .result-panel.abstain .result-title { color: #8A6D1F; }

    .result-title {
        font-size: 16px;
        font-weight: 600;
        margin: 0 0 6px 0;
    }
    .result-body {
        font-size: 14px;
        color: #1A1A1A;
        margin: 0;
    }

    .suggestion-panel {
        border: 1px solid #D8D3CA;
        border-radius: 2px;
        padding: 16px 20px;
        margin-bottom: 8px;
    }
    .suggestion-label {
        font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
        font-size: 11px;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #6B6560;
        margin-bottom: 8px;
    }

    .prob-row {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
    }
    .prob-label {
        width: 160px;
        font-size: 13px;
        color: #1A1A1A;
        flex-shrink: 0;
    }
    .prob-track {
        flex: 1;
        height: 6px;
        background-color: #EFECE6;
        border-radius: 2px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        background-color: #1A1A1A;
    }
    .prob-pct {
        width: 52px;
        font-size: 13px;
        color: #6B6560;
        text-align: right;
        flex-shrink: 0;
    }

    button[kind="primary"],
    [data-testid="stBaseButton-primary"] {
        background-color: #1A1A1A !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 2px !important;
        font-weight: 500 !important;
    }
    button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {
        background-color: #333333 !important;
        color: #FFFFFF !important;
    }
    </style>
""", unsafe_allow_html=True)

# Application header
st.markdown('<div class="main-title">Plant Disease Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-assisted triage for tomato leaf photos</div>', unsafe_allow_html=True)

# Sidebar for info and settings
with st.sidebar:
    st.markdown('<div class="section-header">About</div>', unsafe_allow_html=True)
    st.caption(
        "A small CNN classifies a tomato leaf photo into one of the "
        "trained conditions below and offers a static care suggestion."
    )
    st.markdown("---")
    st.markdown('<div class="section-header">Supported classes</div>', unsafe_allow_html=True)
    try:
        supported_classes = load_class_names()
        st.markdown("\n".join(f"- {name}" for name in supported_classes))
    except (OSError, ValueError) as e:
        st.warning(f"Could not read label_map.json: {e}")
    st.markdown("---")
    st.markdown('<div class="section-header">Confidence threshold</div>', unsafe_allow_html=True)
    confidence_threshold = st.slider(
        "Minimum confidence to report a class",
        min_value=0.0,
        max_value=1.0,
        value=CONFIDENCE_THRESHOLD,
        step=0.05,
        label_visibility="collapsed",
    )
    st.caption(f"Predictions below {confidence_threshold:.0%} confidence are shown as inconclusive.")
    st.markdown("---")
    st.caption("Developed by Avnish Singh")

# The trained model is gitignored (except models/plant_disease_model.h5,
# which is committed) and only exists after train_model.py has been run, or
# after the file has been placed manually. Check for it up front instead of
# letting the import of predict_disease crash the whole app before anything
# renders.
try:
    load_trained_model()
except ModelNotTrainedError as e:
    st.error(str(e))
    st.stop()
except ValueError as e:
    st.error(str(e))
    st.stop()

# Prepare upload directory
UPLOAD_DIR = "uploads"
if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

# Layout: 2 columns
col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.markdown('<div class="section-header">01 Upload</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose an image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Save uploaded file
        image_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(image_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.image(image_path, caption="Uploaded image", width="stretch")

        clean_up = st.checkbox("Delete image from server after prediction", value=True)

with col2:
    st.markdown('<div class="section-header">02 Analysis</div>', unsafe_allow_html=True)

    if uploaded_file is None:
        st.caption("Upload an image to run analysis.")
    else:
        if st.button("Detect Disease", width="stretch", type="primary"):
            with st.spinner("Analyzing image features and removing noise..."):
                try:
                    predicted_class, suggestion, confidence, probabilities = predict_disease(image_path)
                    st.session_state.result = {
                        "file_name": uploaded_file.name,
                        "predicted_class": predicted_class,
                        "suggestion": suggestion,
                        "confidence": confidence,
                        "probabilities": probabilities,
                    }
                except Exception as e:
                    st.session_state.result = None
                    st.error("Something went wrong during prediction.")
                    st.exception(e)

            # Cleanup Logic (the enhanced-image temp file is cleaned up
            # internally by preprocessing.preprocess_image; only the
            # uploaded copy lives here)
            if clean_up:
                try:
                    if os.path.exists(image_path):
                        os.remove(image_path)
                except Exception:
                    pass

        result = st.session_state.get("result")
        if result is not None and result["file_name"] == uploaded_file.name:
            predicted_class = result["predicted_class"]
            suggestion = result["suggestion"]
            confidence = result["confidence"]

            if confidence >= confidence_threshold:
                is_healthy = "Healthy" in predicted_class
                state_class = "healthy" if is_healthy else "disease"
                title = predicted_class.replace("___", " — ").replace("_", " ")

                st.markdown(f"""
                    <div class="result-panel {state_class}">
                        <p class="result-title">{title}</p>
                        <p class="result-body">Confidence: {confidence:.1%}</p>
                    </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                    <div class="suggestion-panel">
                        <div class="suggestion-label">Care suggestion</div>
                        <p class="result-body">{suggestion}</p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                    <div class="result-panel abstain">
                        <p class="result-title">Inconclusive</p>
                        <p class="result-body">Not confident enough to call this. This leaf may
                        have a condition the model was not trained on. Consult an agronomist.</p>
                    </div>
                """, unsafe_allow_html=True)

# Confidence breakdown -- always shown once a prediction exists for the
# currently uploaded file, independent of whether it cleared the threshold.
result = st.session_state.get("result")
if uploaded_file is not None and result is not None and result["file_name"] == uploaded_file.name:
    st.markdown("---")
    st.markdown('<div class="section-header">03 Confidence</div>', unsafe_allow_html=True)

    confidence = result["confidence"]
    st.progress(confidence)
    st.caption(f"Overall confidence: {confidence:.1%}")

    for name, prob in result["probabilities"].items():
        pct = prob * 100
        label = name.replace("___", " — ").replace("_", " ")
        st.markdown(f"""
            <div class="prob-row">
                <div class="prob-label">{label}</div>
                <div class="prob-track"><div class="prob-fill" style="width:{pct:.1f}%"></div></div>
                <div class="prob-pct">{pct:.1f}%</div>
            </div>
        """, unsafe_allow_html=True)
