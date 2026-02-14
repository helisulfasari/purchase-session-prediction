import streamlit as st
import joblib
import pandas as pd

# ==============================
# Page Config
# ==============================
st.set_page_config(page_title="Purchase Prediction App", layout="wide")

# ==============================
# Load Model
# ==============================
model = joblib.load("rf_tuned_best.pkl")
threshold = 0.6

# ==============================
# Header
# ==============================
st.title("Purchase Session Prediction")
st.caption("Model: Random Forest | Threshold: 0.6")
st.divider()

# ==============================
# INPUT SECTION (2 Rows x 3 Columns)
# ==============================
st.subheader("Session Input")

# -------- Row 1 --------
col1, col2, col3 = st.columns(3)

with col1:
    total_events = st.number_input("Total Events", min_value=0, value=3)

with col2:
    unique_products = st.number_input("Unique Products Viewed", min_value=0, value=1)

with col3:
    session_duration = st.number_input("Session Duration (seconds)", min_value=0, value=222)

# -------- Row 2 --------
col4, col5, col6 = st.columns(3)

with col4:
    session_start_hour = st.number_input("Session Start Hour (0-23)", min_value=0, max_value=23, value=12)

with col5:
    avg_price = st.number_input("Average Price", min_value=0.0, value=71.0)

with col6:
    unique_categories_viewed = st.number_input("Unique Categories Viewed", min_value=0, value=1)

st.divider()

# ==============================
# PREDICTION SECTION
# ==============================

input_data = pd.DataFrame([[  
    total_events,
    unique_products,
    session_duration,
    session_start_hour,
    avg_price,
    unique_categories_viewed
]], columns=[
    'total_events',
    'unique_products',
    'session_duration',
    'session_start_hour',
    'avg_price',
    'unique_categories_viewed'
])

proba = model.predict_proba(input_data)[0][1]

# Title (centered, dekat hasil)
st.markdown(
    "<h3 style='text-align: center; margin-bottom: 12px;'>Purchase Probability</h3>",
    unsafe_allow_html=True
)

# Status logic
status_text = "High Purchase Potential" if proba >= threshold else "Low Purchase Potential"
status_color = "#2ecc71" if proba >= threshold else "#f1c40f"

# Probability + Status (nempel satu baris)
st.markdown(
    f"""
    <div style="display: flex; justify-content: center; align-items: center; gap: 14px;">
        <span style="font-size: 52px; font-weight: 700;">
            {proba:.2%}
        </span>
        <span style="font-size: 20px; color: {status_color}; font-weight: 600;">
            {status_text}
        </span>
    </div>
    """,
    unsafe_allow_html=True
)