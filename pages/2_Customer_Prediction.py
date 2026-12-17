
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load trained model
model = joblib.load("model/churn_model.pkl")

st.title("Customer Churn Prediction System")
st.write("Predict whether a customer is likely to leave.")

st.header("Enter Customer Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )
    monthly = st.number_input(
        "Monthly Charges", 0.0, 200.0, 70.0
    )
    total = st.number_input(
        "Total Charges", 0.0, 10000.0, 840.0
    )

with col2:
    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )
    tech = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )
    online = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )
    paperless = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )

# Create complete input using dataset defaults
# Change these defaults if your dataset differs.
input_data = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": "No",
    "Dependents": "No",
    "tenure": tenure,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": internet,
    "OnlineSecurity": online,
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": tech,
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}])

if st.button("Predict Customer Churn", type="primary"):

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error("Customer is likely to leave.")
    else:
        st.success("Customer is likely to stay.")

    if probability >= 0.7:
        st.warning("High churn risk")
    elif probability >= 0.4:
        st.info("Medium churn risk")
    else:
        st.success("Low churn risk")
