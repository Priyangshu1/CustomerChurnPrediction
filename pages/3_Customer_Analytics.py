
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# Load actual dataset
df = pd.read_csv(
    "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Dashboard heading
st.title("Customer Churn Analytics Dashboard")
st.write("Analysis of customer retention and churn patterns.")

# Calculate statistics
total_customers = len(df)
churned = (df["Churn"] == "Yes").sum()
retained = (df["Churn"] == "No").sum()
churn_rate = (churned / total_customers) * 100

# KPI cards
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Churned Customers", f"{churned:,}")
col3.metric("Retained Customers", f"{retained:,}")
col4.metric("Churn Rate", f"{churn_rate:.2f}%")

st.divider()

# Churn distribution
st.header("1. Customer Churn Distribution")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()

    ax.pie(
        [churned, retained],
        labels=["Churned", "Retained"],
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Churn vs Retained Customers")
    st.pyplot(fig)
    plt.close(fig)

with col2:
    churn_data = pd.DataFrame({
        "Customer Type": ["Churned", "Retained"],
        "Count": [churned, retained]
    })

    st.bar_chart(
        churn_data.set_index("Customer Type")
    )

# Contract analysis
st.divider()
st.header("2. Contract-wise Churn Analysis")

contract_data = pd.crosstab(
    df["Contract"],
    df["Churn"]
)

st.bar_chart(contract_data)

# Churn percentage by contract
contract_rate = (
    df.groupby("Contract")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

st.subheader("Churn Rate by Contract Type")
st.bar_chart(contract_rate)

# Monthly charges analysis
st.divider()
st.header("3. Monthly Charges Analysis")

monthly_data = df.groupby("Churn")["MonthlyCharges"].mean()

st.bar_chart(monthly_data)

st.write("Average monthly charges by churn status:")
st.dataframe(monthly_data.rename("Average Monthly Charges"))

# Tenure analysis
st.divider()
st.header("4. Customer Tenure Analysis")

tenure_data = df.groupby("Churn")["tenure"].mean()

st.bar_chart(tenure_data)

st.write("Average customer tenure:")
st.dataframe(tenure_data.rename("Average Tenure (Months)"))

# Conclusion
st.divider()
st.header("5. Business Insights")

st.write(f"""
- Total customers analysed: {total_customers:,}
- Customers who left: {churned:,}
- Customers retained: {retained:,}
- Overall churn rate: {churn_rate:.2f}%
""")

st.success(
    "Analytics dashboard generated using the actual customer dataset."
)
