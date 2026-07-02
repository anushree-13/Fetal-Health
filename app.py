"""
app.py — AI Powered Fetal Health Dashboard
Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import tensorflow as tf
import joblib
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

# ─────────────────────────────────────────────────────────────
# Page layout
# ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Fetal Health Dashboard", layout="wide")
st.title("🩺 AI Powered Fetal Health Dashboard")

# ─────────────────────────────────────────────────────────────
# Load Models (cached so they don't reload on every interaction)
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model("binary_abnormality_model.h5")
    xgb = joblib.load("xgboost_tabular_model.pkl")
    return cnn, xgb

cnn_model, xgb_model = load_models()

# ─────────────────────────────────────────────────────────────
# Condition map — MUST match Colab training target column:
#   0 = Normal (not used here since CNN handles this)
#   1 = Down Syndrome
#   2 = Edward Syndrome
#   3 = Patau Syndrome
#   4 = Turner Syndrome
# ─────────────────────────────────────────────────────────────
CONDITION_MAP = {
    0: "Normal",
    1: "Down Syndrome",
    2: "Edward Syndrome",
    3: "Patau Syndrome",
    4: "Turner Syndrome",
}

RECOMMENDATIONS = {
    0: "Healthy pregnancy — no abnormality detected. Continue routine prenatal care.",
    1: "Down Syndrome indicated. Consult a genetic counsellor and maternal-fetal specialist immediately.",
    2: "Edward Syndrome indicated. Consult a genetic counsellor and maternal-fetal specialist immediately.",
    3: "Patau Syndrome indicated. Consult a genetic counsellor and maternal-fetal specialist immediately.",
    4: "Turner Syndrome indicated. Consult a genetic counsellor and maternal-fetal specialist immediately.",
}



# ─────────────────────────────────────────────────────────────
# Inputs
# ─────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload Ultrasound Image", type=["png", "jpg", "jpeg"]
)

st.subheader("Enter Maternal Details")

col1, col2 = st.columns(2)
with col1:
    maternal_age      = st.number_input("Maternal Age", min_value=18, max_value=50, value=28)
    diabetes          = st.selectbox("Diabetes (0 = No, 1 = Yes)", [0, 1])
    hypertension      = st.selectbox("Hypertension (0 = No, 1 = Yes)", [0, 1])
with col2:
    family_history    = st.selectbox("Family History of Chromosomal Disorders (0 = No, 1 = Yes)", [0, 1])
    gestational_week  = st.number_input("Gestational Week", min_value=1, max_value=40, value=12)

# ─────────────────────────────────────────────────────────────
# Predict button
# ─────────────────────────────────────────────────────────────
if st.button("Predict"):

    if uploaded_file is None:
        st.warning("Please upload an ultrasound image before predicting.")
        st.stop()

    # ── Step 1: Preprocess image (match Colab preprocessing exactly) ──
    img = Image.open(uploaded_file).convert("RGB").resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    img_array = preprocess_input(img_array)            # EfficientNet preprocessing
    img_array = np.expand_dims(img_array, axis=0)      # shape: (1, 224, 224, 3)

    # ── Step 2: CNN binary prediction ──
    cnn_output = cnn_model.predict(img_array)[0][0]    # sigmoid output in [0, 1]

    # cnn_output interpretation:
    #   Training class_indices = {'abnormal': 0, 'normal': 1}
    #   sigmoid output = P(class=1) = P(normal)
    #   So: output >= 0.5 → Normal, output < 0.5 → Abnormal
    is_abnormal = cnn_output < 0.5

    # Risk % = probability of being abnormal (for display)
    risk_percent = round((1.0 - cnn_output) * 100, 2)

    # ── Step 3: Display results ──
    st.markdown("---")

    if not is_abnormal:
        # ── NORMAL ──
        st.success("✅ Healthy Pregnancy / No Abnormality Detected")
        st.metric("Risk Percentage", f"{risk_percent}%")

    else:
        # ── ABNORMAL — run XGBoost to find subtype ──

        # Build tabular input — EXACTLY 5 features, EXACTLY this order
        # matching FEATURE_COLS = ['maternal_age','diabetes','hypertension',
        #                          'family_history','gestational_week']
        tabular_input = np.array([[
            maternal_age,
            diabetes,
            hypertension,
            family_history,
            gestational_week
        ]], dtype=np.float32)

        # Get XGBoost prediction and probabilities
        subtype       = int(xgb_model.predict(tabular_input)[0])
        subtype_proba = xgb_model.predict_proba(tabular_input)[0]   # length-5 array

        # If XGBoost says "Normal" (0) but CNN says abnormal, use next most likely abnormal class
        if subtype == 0:
            # Pick the abnormal class with highest probability
            abnormal_proba = subtype_proba[1:]         # classes 1-4
            subtype = int(np.argmax(abnormal_proba)) + 1

        condition    = CONDITION_MAP.get(subtype, "Unknown")
        recommendation = RECOMMENDATIONS.get(subtype, "Consult a specialist.")

        st.error("⚠️ Abnormality Detected")
        st.metric("Risk Percentage", f"{risk_percent}%")

        st.write("### Possible Condition")
        st.write(f"**{condition}**")

       
        st.write("### Recommendation")
        st.warning(recommendation)

    st.markdown("---")
    st.caption(
        "⚠️ This tool is for research/screening purposes only and does not replace "
        "clinical diagnosis. Always consult a qualified medical professional."
    )