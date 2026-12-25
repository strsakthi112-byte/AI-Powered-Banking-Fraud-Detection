
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load saved model and preprocessing files
model = joblib.load("fraud_detection_model.pkl")
scaler = joblib.load("fraud_scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# Dashboard configuration
st.set_page_config(
    page_title="Banking Fraud Detection",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 AI-Powered Banking Fraud Detection")
st.write("Transaction Risk Analysis and Fraud Prediction")

st.divider()

st.subheader("Enter Transaction Details")

user_input = {}

with st.form("fraud_form"):

    for col in feature_columns:

        if col in label_encoders:
            options = label_encoders[col].classes_.tolist()

            user_input[col] = st.selectbox(
                f"Select {col}",
                options
            )

        else:
            user_input[col] = st.number_input(
                f"Enter {col}",
                min_value=0.0,
                value=100.0
            )

    submitted = st.form_submit_button(
        "Predict Transaction"
    )

if submitted:

    input_df = pd.DataFrame(
        [user_input],
        columns=feature_columns
    )

    for col, encoder in label_encoders.items():
        input_df[col] = encoder.transform(
            input_df[col].astype(str)
        )

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Potential Fraud Transaction Detected!")
    else:
        st.success("✅ Genuine Transaction")

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_scaled)[0][1]

        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )
        




