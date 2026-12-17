
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Customer Risk Analysis",
    page_icon="🎯",
    layout="wide"
)

st.title("Customer Churn Risk Analysis")
st.write(
    "Identify customers at risk of leaving and "
    "generate customer retention recommendations."
)

# Load trained Logistic Regression model
@st.cache_resource
def load_model():
    return joblib.load("model/churn_model.pkl")

# Load dataset
@st.cache_data
def load_dataset():
    return pd.read_csv(
        "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

model = load_model()
df = load_dataset()

# Prepare data
customer_ids = df["customerID"].copy()

X = df.drop(
    columns=["customerID", "Churn"]
).copy()

X["TotalCharges"] = pd.to_numeric(
    X["TotalCharges"], errors="coerce"
)

# Predict churn probability
probabilities = model.predict_proba(X)[:, 1]

# Create risk analysis dataframe
risk_df = pd.DataFrame({
    "Customer ID": customer_ids,
    "Churn Probability": probabilities,
    "Contract": df["Contract"],
    "Tenure": df["tenure"],
    "Monthly Charges": df["MonthlyCharges"],
    "Internet Service": df["InternetService"],
    "Tech Support": df["TechSupport"],
    "Online Security": df["OnlineSecurity"],
    "Historical Churn": df["Churn"]
})

# Classify risk levels
risk_df["Risk Level"] = np.select(
    [
        risk_df["Churn Probability"] <= 0.30,
        risk_df["Churn Probability"] <= 0.60
    ],
    ["Low", "Medium"],
    default="High"
)

# Generate retention recommendations
monthly_median = df["MonthlyCharges"].median()

def recommend_retention(row):

    recommendations = []

    if row["Contract"] == "Month-to-month":
        recommendations.append(
            "Offer a discounted long-term contract"
        )

    if row["Tenure"] <= 12:
        recommendations.append(
            "Provide onboarding support and regular follow-ups"
        )

    if (
        row["Internet Service"] != "No"
        and row["Tech Support"] == "No"
    ):
        recommendations.append(
            "Offer a technical support package"
        )

    if (
        row["Internet Service"] != "No"
        and row["Online Security"] == "No"
    ):
        recommendations.append(
            "Offer an online security package"
        )

    if row["Monthly Charges"] >= monthly_median:
        recommendations.append(
            "Review pricing and offer a suitable plan"
        )

    if not recommendations:
        recommendations.append(
            "Maintain service quality and regular engagement"
        )

    return "; ".join(recommendations)


risk_df["Retention Recommendation"] = risk_df.apply(
    recommend_retention, axis=1
)

# Dashboard heading
st.divider()

st.header("1. Customer Risk Overview")

total = len(risk_df)

high_risk = (
    risk_df["Risk Level"] == "High"
).sum()

medium_risk = (
    risk_df["Risk Level"] == "Medium"
).sum()

low_risk = (
    risk_df["Risk Level"] == "Low"
).sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total:,}")
col2.metric("High Risk", f"{high_risk:,}")
col3.metric("Medium Risk", f"{medium_risk:,}")
col4.metric("Low Risk", f"{low_risk:,}")

# Risk distribution
st.divider()
st.header("2. Customer Risk Distribution")

risk_counts = risk_df["Risk Level"].value_counts().reindex(
    ["High", "Medium", "Low"], fill_value=0
)

col1, col2 = st.columns(2)

with col1:
    st.bar_chart(risk_counts)

with col2:
    fig, ax = plt.subplots()

    ax.pie(
        risk_counts,
        labels=risk_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Customer Risk Distribution")

    st.pyplot(fig)
    plt.close(fig)

# High-risk customers
st.divider()
st.header("3. High-Risk Customer Identification")

high_risk_df = risk_df[
    risk_df["Risk Level"] == "High"
].sort_values(
    by="Churn Probability",
    ascending=False
)

st.write(
    "Customers with predicted churn probability above 60%."
)

st.dataframe(
    high_risk_df[
        [
            "Customer ID",
            "Churn Probability",
            "Contract",
            "Tenure",
            "Monthly Charges",
            "Retention Recommendation"
        ]
    ].style.format({
        "Churn Probability": "{:.2%}",
        "Monthly Charges": "{:.2f}"
    }),
    use_container_width=True
)

# Individual risk search
st.divider()
st.header("4. Search Customer")

customer_id = st.selectbox(
    "Select Customer ID",
    risk_df["Customer ID"].tolist()
)

selected = risk_df[
    risk_df["Customer ID"] == customer_id
].iloc[0]

st.metric(
    "Predicted Churn Probability",
    f"{selected['Churn Probability']:.2%}"
)

st.write("Risk Level:", selected["Risk Level"])

st.write(
    "Retention Recommendation:",
    selected["Retention Recommendation"]
)

# Download report
st.divider()
st.header("5. Download Customer Risk Report")

csv_data = risk_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Risk Analysis CSV",
    data=csv_data,
    file_name="customer_risk_analysis.csv",
    mime="text/csv"
)

st.success(
    "Customer risk analysis completed successfully!"
)
