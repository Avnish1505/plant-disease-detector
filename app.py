import os

import streamlit as st

from predict_disease import (
    ModelNotTrainedError,
    load_class_names,
    load_trained_model,
    predict_disease,
)

# Page configuration
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 45px;
        font-weight: 700;
        color: #2e7d32;
        text-align: center;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 20px;
        color: #555;
        text-align: center;
        margin-bottom: 30px;
    }
    .result-card {
        background-color: #f1f8e9;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #43a047;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# Application Header
st.markdown('<div class="main-header">🌿 Plant Disease Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Empowering Farmers & Botanists with AI-driven Plant Care</div>', unsafe_allow_html=True)

# Sidebar for info and settings
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/628/628283.png", width=100)
    st.title("About the App")
    st.info("This AI model uses a Convolutional Neural Network (CNN) to analyze plant leaves and classify them.")
    st.markdown("---")
    st.markdown("### Supported Classes")
    try:
        supported_classes = load_class_names()
        st.markdown("\n".join(f"- {name}" for name in supported_classes))
    except (OSError, ValueError) as e:
        st.warning(f"Could not read label_map.json: {e}")
    st.markdown("---")
    st.caption("Developed by Avnish Singh")

# The trained model is gitignored and only exists after train_model.py has
# been run. Check for it up front instead of letting the import of
# predict_disease crash the whole app before anything renders.
try:
    load_trained_model()
except ModelNotTrainedError as e:
    st.error(f"⚠️ {e}")
    st.stop()
except ValueError as e:
    st.error(f"⚠️ {e}")
    st.stop()

# Prepare upload directory
UPLOAD_DIR = "uploads"
if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

st.write("---")

# Layout: 2 Columns
col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.subheader("📥 Upload Leaf Image")
    uploaded_file = st.file_uploader("Choose an image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Save uploaded file
        image_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(image_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Display uploaded image with a nice styling
        st.image(image_path, caption="Uploaded Image", use_container_width=True)

        # Optional: Clean uploads folder checkbox
        clean_up = st.checkbox("🧹 Delete image from server after prediction", value=True)

with col2:
    if uploaded_file is None:
        st.info("👈 Please upload an image to see the AI analysis here.")
    else:
        st.subheader("🔬 AI Analysis Results")

        # Predict button
        if st.button("🚀 Detect Disease", use_container_width=True, type="primary"):
            with st.spinner("🔍 Analyzing image features & removing noise..."):
                try:
                    prediction, suggestion = predict_disease(image_path)

                    # Conditional coloring based on health
                    if "Healthy" in prediction:
                        st.success(f"🎉 **Good News!** The leaf is classified as **{prediction}**.")
                    else:
                        st.error(f"⚠️ **Disease Detected:** {prediction}")

                    # Show suggestion in custom styled box
                    st.markdown(f"""
                        <div class="result-card">
                            <h4>💡 Treatment & Care Suggestion:</h4>
                            <p style="font-size: 16px;">{suggestion}</p>
                        </div>
                    """, unsafe_allow_html=True)

                except Exception as e:
                    st.error("⚠️ Something went wrong during prediction.")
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
