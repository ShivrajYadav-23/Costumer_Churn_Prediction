"""
Bonus: Streamlit app for Customer Churn Prediction (simplified version).
Run with:  streamlit run app.py
Requires churn_pipeline.pkl (produced by churn_analysis_simple.ipynb).
"""

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Churn Predictor", page_icon="📊", layout="centered")

# --- Load the trained pipeline (preprocessing + model bundled together) ---
model = joblib.load('churn_pipeline.pkl')

st.title("📊 Customer Churn Predictor")
st.caption("Fill in a customer's details and get an instant churn risk prediction.")

st.divider()

# --- Input form: everything submits together with one button ---
with st.form("churn_form"):
    st.subheader("Account details")
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.slider("Tenure (months with the company)", 0, 72, 12)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    with col2:
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0, step=5.0)
        paperless = st.radio("Paperless Billing", ["Yes", "No"], horizontal=True)

    st.subheader("Services")
    col3, col4 = st.columns(2)
    with col3:
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    with col4:
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])

    submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

# --- Prediction ---
if submitted:
    input_df = pd.DataFrame([{
        'tenure': tenure,
        'MonthlyCharges': monthly_charges,
        'Contract': contract,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'TechSupport': tech_support,
        'PaymentMethod': payment_method,
        'PaperlessBilling': paperless
    }])

    # The pipeline handles scaling + encoding internally — just predict.
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.divider()
    st.subheader("Result")

    if prediction == 1:
        st.error(f"⚠️ **High churn risk** — {probability:.0%} predicted probability")
        st.write("Consider a retention offer: discount, contract upgrade, or a support call.")
    else:
        st.success(f"✅ **Likely to stay** — {probability:.0%} predicted churn probability")

    st.progress(float(probability))
