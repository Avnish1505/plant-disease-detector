import os

import streamlit as st

from explain import explain_prediction
from predict_disease import (
    ModelNotTrainedError,
    load_class_names,
    load_trained_model,
    predict_disease,
)
from preprocessing import preprocess_image

CONFIDENCE_THRESHOLD = 0.60

# Fixed demo images so a live demo never depends on the file picker. One
# clear, correctly-classified image per class from the PlantVillage
# holdout set (see scripts/local_eval.py).
SAMPLE_IMAGES = {
    "Early blight": {
        "path": "test_image/holdout/Tomato___Early_blight/0e39c18a-9e04-4f6b-b557-dc0e944d22e5___RS_Erly.B 9501.JPG",
        "label": "Sample: Early blight",
    },
    "Healthy": {
        "path": "test_image/holdout/Tomato___Healthy/1ddf5950-e27f-4928-8f4e-33242953e306___RS_HL 0181.JPG",
        "label": "Sample: Healthy",
    },
    "Leaf Mold": {
        "path": "test_image/holdout/Tomato___Leaf_Mold/00694db7-3327-45e0-b4da-a8bb7ab6a4b7___Crnl_L.Mold 6923.JPG",
        "label": "Sample: Leaf Mold",
    },
}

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

if "active_image" not in st.session_state:
    st.session_state.active_image = None
if "handled_upload_name" not in st.session_state:
    st.session_state.handled_upload_name = None

with col1:
    st.markdown('<div class="section-header">01 Upload</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose an image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

    st.caption("Or try a sample:")
    sample_cols = st.columns(3)
    clicked_sample = None
    for col, class_label in zip(sample_cols, SAMPLE_IMAGES):
        if col.button(f"Try: {class_label}", width="stretch"):
            clicked_sample = SAMPLE_IMAGES[class_label]

    if clicked_sample is not None:
        st.session_state.active_image = {
            "path": clicked_sample["path"],
            "label": clicked_sample["label"],
            "source": "sample",
        }
    elif uploaded_file is not None and uploaded_file.name != st.session_state.handled_upload_name:
        image_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(image_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.session_state.active_image = {
            "path": image_path,
            "label": uploaded_file.name,
            "source": "upload",
        }
        st.session_state.handled_upload_name = uploaded_file.name

    active_image = st.session_state.active_image
    clean_up = False
    if active_image is not None:
        st.image(active_image["path"], caption=active_image["label"], width="stretch")
        if active_image["source"] == "upload":
            clean_up = st.checkbox("Delete image from server after prediction", value=True)

with col2:
    st.markdown('<div class="section-header">02 Analysis</div>', unsafe_allow_html=True)

    if active_image is None:
        st.caption("Upload an image or try a sample to run analysis.")
    else:
        if st.button("Detect Disease", width="stretch", type="primary"):
            with st.spinner("Analyzing image features and removing noise..."):
                try:
                    predicted_class, suggestion, confidence, probabilities, latency_seconds = predict_disease(active_image["path"])

                    # Grad-CAM explanation for the predicted class. Computed
                    # here (image file still on disk, before cleanup below)
                    # using the same model and preprocessing as the
                    # prediction above. A failure here shouldn't take down
                    # an otherwise-successful prediction -- it's reported
                    # separately and 04 EXPLANATION shows a message instead
                    # of a heatmap rather than fabricating one.
                    gradcam_overlay = None
                    gradcam_error = None
                    try:
                        explain_model, explain_class_names = load_trained_model()
                        preprocessed = preprocess_image(active_image["path"], scale=False)
                        class_index = explain_class_names.index(predicted_class)
                        gradcam_overlay = explain_prediction(explain_model, preprocessed, class_index)
                    except Exception as explain_exc:
                        gradcam_error = str(explain_exc)

                    st.session_state.result = {
                        "image_label": active_image["label"],
                        "predicted_class": predicted_class,
                        "suggestion": suggestion,
                        "confidence": confidence,
                        "probabilities": probabilities,
                        "latency_seconds": latency_seconds,
                        "gradcam_overlay": gradcam_overlay,
                        "gradcam_error": gradcam_error,
                    }
                except Exception as e:
                    st.session_state.result = None
                    st.error("Something went wrong during prediction.")
                    st.exception(e)

            # Cleanup Logic (the enhanced-image temp file is cleaned up
            # internally by preprocessing.preprocess_image; only the
            # uploaded copy lives here -- sample images under
            # test_image/holdout/ are never deleted).
            if clean_up:
                try:
                    if os.path.exists(active_image["path"]):
                        os.remove(active_image["path"])
                except Exception:
                    pass

        result = st.session_state.get("result")
        if result is not None and result["image_label"] == active_image["label"]:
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
# active image, independent of whether it cleared the threshold.
result = st.session_state.get("result")
if active_image is not None and result is not None and result["image_label"] == active_image["label"]:
    st.markdown("---")
    st.markdown('<div class="section-header">03 Confidence</div>', unsafe_allow_html=True)

    confidence = result["confidence"]
    st.progress(confidence)
    st.caption(f"Overall confidence: {confidence:.1%}")
    st.caption(f"Predicted in {result['latency_seconds']:.2f}s")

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

    st.markdown("---")
    st.markdown('<div class="section-header">04 Explanation</div>', unsafe_allow_html=True)

    if result.get("gradcam_overlay") is not None:
        explain_col1, explain_col2 = st.columns(2, gap="large")
        with explain_col1:
            st.image(active_image["path"], caption="Original", width="stretch")
        with explain_col2:
            st.image(result["gradcam_overlay"], caption="Grad-CAM", width="stretch")
        st.caption("Warmer areas are the regions that most influenced the prediction.")
    else:
        st.caption(f"Explanation unavailable: {result.get('gradcam_error', 'unknown error')}")
