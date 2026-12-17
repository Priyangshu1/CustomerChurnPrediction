import plotly.graph_objects as go
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from textwrap import dedent

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown(dedent("""
<style>

.stApp {
    background-color: #F4F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background-color: #10213A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

h1, h2, h3 {
    color: #14243D !important;
    font-weight: 700 !important;
}

p, li {
    color: #475569;
}

/* Sidebar */


.sidebar-brand {
    padding: 18px 0 22px 0;
    text-align: left;
}

.sidebar-brand h2 {
    color: white !important;
    font-size: 25px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 6px;
}

.sidebar-brand p {
    color: #AFC0D5 !important;
    font-size: 12px;
    margin-top: 0;
}


/* KPI Cards */

.kpi-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 22px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    min-height: 115px;
}

.kpi-label {
    color: #64748B !important;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 12px;
}

.kpi-value {
    color: #14243D !important;
    font-size: 29px;
    font-weight: 750;
}

/* Insight Cards */

.insight-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 22px;
    min-height: 190px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
}

.insight-title {
    color: #14243D !important;
    font-size: 19px;
    font-weight: 700;
}

.insight-description {
    color: #64748B !important;
    font-size: 14px;
}

.insight-value {
    font-size: 29px;
    font-weight: 750;
    margin-top: 20px;
}

.red-value {
    color: #E05252 !important;
}

.green-value {
    color: #059669 !important;
}

/* About Cards */

.about-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 28px;
    color: #334155 !important;
    min-height: 250px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
}

.about-card h3 {
    color: #14243D !important;
    margin-bottom: 20px;
}

.about-card p {
    color: #334155 !important;
    line-height: 1.8;
    margin-bottom: 14px;
}

/* Tabs */

.stTabs [data-baseweb="tab"] {
    color: #334155 !important;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #DC4455 !important;
}

/* Footer */

.footer {
    text-align: center;
    color: #64748B !important;
    font-size: 13px;
    padding: 20px;
}

.footer p {
    color: #64748B !important;
}

hr {
    border-color: #DCE3EC;
}

</style>
"""), unsafe_allow_html=True)


# ==========================================
# 3. LOAD CUSTOMER DATASET
# ==========================================

DATA_PATH = (
    Path(__file__).parent
    / "dataset"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)


@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    return df


try:
    df = load_data()

except FileNotFoundError:
    st.error(
        "Dataset not found. Please check the dataset folder."
    )
    st.stop()

except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()


# ==========================================
# 4. CALCULATE BUSINESS STATISTICS
# ==========================================

total = len(df)

churned = (df["Churn"] == "Yes").sum()

retained = (df["Churn"] == "No").sum()

churn_rate = (
    churned / total * 100 if total > 0 else 0
)

retention_rate = (
    retained / total * 100 if total > 0 else 0
)

avg_monthly = df["MonthlyCharges"].mean()

avg_tenure = df["tenure"].mean()


# ==========================================
# 5. CONTRACT CHURN ANALYSIS
# ==========================================

contract_churn = (
    df.groupby("Contract")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

highest_contract = contract_churn.idxmax()

highest_contract_rate = contract_churn.max()


# ==========================================
# 6. REUSABLE KPI CARD FUNCTION
# ==========================================

def show_kpi(column, label, value):

    with column:

        html = f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """

        st.html(dedent(html))



# ==========================================
# 7. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <h2>◈ CHURN AI</h2>
        <p>Customer Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        "<p style='color:#AFC0D5 !important;"
        "font-size:12px; font-weight:600;'>"
        "PROJECT STATUS</p>",
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style="
    background:#173B37;
    border:1px solid #24584F;
    border-radius:9px;
    padding:12px;
    color:#D1FAE5;
    font-size:14px;">
    ● &nbsp; System Online
    </div>
    """, unsafe_allow_html=True)

    st.caption("Version 1.0.0")



# ==========================================
# 8. MAIN DASHBOARD HEADER
# ==========================================

st.markdown("""
<h1 style="color:#14243D;">
    Customer Churn Intelligence
</h1>

<p style="color:#64748B; font-size:16px;">
    Machine Learning Based Customer Retention
    & Analytics Platform
</p>
""", unsafe_allow_html=True)

st.divider()


# ==========================================
# 9. BUSINESS OVERVIEW
# ==========================================

st.subheader("Business Overview")

c1, c2, c3, c4 = st.columns(4, gap="medium")

show_kpi(c1, "TOTAL CUSTOMERS", f"{total:,}")

show_kpi(c2, "CHURNED CUSTOMERS", f"{churned:,}")

show_kpi(c3, "RETAINED CUSTOMERS", f"{retained:,}")

show_kpi(c4, "CHURN RATE", f"{churn_rate:.2f}%")


st.write("")
st.divider()





# ==========================================
# 10. CUSTOMER CHURN DISTRIBUTION
# ==========================================

st.subheader("Customer Churn Distribution")

col1, col2 = st.columns(2, gap="large")

# DONUT CHART
with col1:

    donut_fig = go.Figure(
        data=[
            go.Pie(
                labels=["Churned", "Retained"],
                values=[churned, retained],
                hole=0.65,
                marker=dict(
                    colors=["#E05252", "#2496D2"],
                    line=dict(color="white", width=3)
                ),
                textinfo="percent",
                textposition="inside",
                textfont=dict(size=15, color="white"),
                sort=False
            )
        ]
    )

    donut_fig.update_layout(
        title=dict(
            text="Churn vs Retained Customers",
            x=0.5,
            font=dict(size=17, color="#14243D")
        ),
        height=360,
        margin=dict(l=20, r=20, t=65, b=25),
        paper_bgcolor="white",
        plot_bgcolor="white",
        showlegend=True,
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.02
        ),
        font=dict(color="#14243D")
    )

    st.plotly_chart(
        donut_fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )


# CUSTOMER COUNT BAR CHART
with col2:

    bar_fig = go.Figure(
        data=[
            go.Bar(
                x=["Churned", "Retained"],
                y=[churned, retained],
                marker_color=["#E05252", "#2496D2"],
                text=[f"{churned:,}", f"{retained:,}"],
                textposition="outside",
                textfont=dict(
                    size=14,
                    color="#14243D"
                )
            )
        ]
    )

    bar_fig.update_layout(
        title=dict(
            text="Customer Count Comparison",
            x=0.5,
            font=dict(size=17, color="#14243D")
        ),
        height=360,
        margin=dict(l=55, r=25, t=65, b=45),
        paper_bgcolor="white",
        plot_bgcolor="white",
        showlegend=False,
        font=dict(color="#14243D"),
        yaxis=dict(
            title="Number of Customers",
            range=[0, max(churned, retained) * 1.2],
            gridcolor="#E9EEF5",
            zeroline=False
        ),
        xaxis=dict(
            showgrid=False
        )
    )

    st.plotly_chart(
        bar_fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

st.divider()



# ==========================================
# 11. CUSTOMER INSIGHTS
# ==========================================

st.subheader("Customer Insights")

i1, i2 = st.columns(2, gap="medium")


# ------------------------------------------
# CONTRACT INSIGHT
# ------------------------------------------

with i1:

    insight_html = f"""
    <div class="insight-card">

        <div class="insight-title">
            Contract Churn Insight
        </div>

        <p class="insight-description">
            The highest churn rate occurs among
            <b>{highest_contract}</b> customers.
        </p>

        <div class="insight-value red-value">
            {highest_contract_rate:.2f}%
        </div>

        <p class="insight-description">
            Contract-specific churn rate
        </p>

    </div>
    """

    st.html(dedent(insight_html))


# ------------------------------------------
# RETENTION INSIGHT
# ------------------------------------------

with i2:

    retention_html = f"""
    <div class="insight-card">

        <div class="insight-title">
            Customer Retention
        </div>

        <p class="insight-description">
            Percentage of customers who continue
            using the service.
        </p>

        <div class="insight-value green-value">
            {retention_rate:.2f}%
        </div>

        <p class="insight-description">
            Historical retention rate
        </p>

    </div>
    """

    st.html(dedent(retention_html))


st.write("")
st.divider()


# ==========================================
# 12. CUSTOMER BUSINESS METRICS
# ==========================================

st.subheader("Customer Business Metrics")

m1, m2 = st.columns(2, gap="medium")

show_kpi(
    m1,
    "AVERAGE MONTHLY CHARGES",
    f"${avg_monthly:.2f}"
)

show_kpi(
    m2,
    "AVERAGE CUSTOMER TENURE",
    f"{avg_tenure:.1f} months"
)

st.write("")


# ==========================================
# 13. CHURN RATE BY CONTRACT
# ==========================================

st.subheader("Churn Rate by Contract")

fig, ax = plt.subplots(figsize=(11, 4))

fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")

contract_colors = [
    "#E05252" if name == "Month-to-month"
    else "#2496D2"
    for name in contract_churn.index
]

bars = ax.bar(
    contract_churn.index,
    contract_churn.values,
    color=contract_colors,
    width=0.55
)

ax.set_ylabel(
    "Churn Rate (%)",
    color="#14243D"
)

ax.set_xlabel(
    "Contract Type",
    color="#14243D"
)

ax.set_title(
    "Customer Churn Rate by Contract Type",
    color="#14243D",
    fontsize=16,
    pad=20
)

ax.tick_params(colors="#14243D")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    axis="y",
    alpha=0.2
)

ax.set_axisbelow(True)

for bar in bars:

    height = bar.get_height()

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}%",
        ha="center",
        va="bottom",
        color="#14243D",
        fontsize=11
    )

fig.tight_layout()

st.pyplot(fig, use_container_width=True)

plt.close(fig)


st.divider()


# ==========================================
# 14. ABOUT THIS PROJECT
# ==========================================

st.subheader("About This Project")

tab1, tab2, tab3 = st.tabs([
    "Project Overview",
    "Technology Stack",
    "Future Scope"
])


# ------------------------------------------
# PROJECT OVERVIEW
# ------------------------------------------

with tab1:

    st.html("""
    <div class="about-card">

        <h3>Project Overview</h3>

        <p>
        The Customer Churn Prediction System is a
        machine learning-based application designed
        to predict customer churn and analyse
        customer retention patterns.
        </p>

        <p>
        It uses historical telecommunications
        customer information to identify customers
        who may discontinue their services.
        </p>

        <p>
        The system helps understand customer
        behaviour and provides useful business
        insights for improving customer retention.
        </p>

    </div>
    """)


# ------------------------------------------
# TECHNOLOGY STACK
# ------------------------------------------

with tab2:

    st.html("""
    <div class="about-card">

        <h3>Technology Stack</h3>

        <p>
            <b>Programming Language:</b> Python
        </p>

        <p>
            <b>Frontend / User Interface:</b>
            Streamlit
        </p>

        <p>
            <b>Data Processing:</b>
            Pandas, NumPy
        </p>

        <p>
            <b>Data Visualization:</b>
            Matplotlib, Seaborn, Plotly
        </p>

        <p>
            <b>Machine Learning:</b>
            Scikit-learn
        </p>

        <p>
            <b>Model Storage:</b>
            Joblib / Pickle
        </p>

        <p>
        These technologies are used for data preprocessing,
        exploratory data analysis, model training,
        prediction and interactive visualization.
        </p>

    </div>
    """)


# ------------------------------------------
# FUTURE SCOPE
# ------------------------------------------

with tab3:

    st.html("""
    <div class="about-card">

        <h3>Future Scope</h3>

        <p>
            <b>1. Advanced Machine Learning:</b>
            Implement advanced algorithms such as
            XGBoost, Gradient Boosting and Neural Networks.
        </p>

        <p>
            <b>2. Real-Time Prediction:</b>
            Enable real-time customer churn prediction
            using continuously updated customer data.
        </p>

        <p>
            <b>3. Customer Segmentation:</b>
            Group customers according to their behaviour,
            usage patterns and churn risk.
        </p>

        <p>
            <b>4. Personalized Retention Strategies:</b>
            Suggest suitable offers and retention
            strategies for high-risk customers.
        </p>

        <p>
            <b>5. Cloud Deployment:</b>
            Deploy the application on cloud platforms
            to make it accessible to businesses.
        </p>

    </div>
    """)


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.html("""
<div class="footer">

    <b>Customer Churn Prediction System</b>

    <p>
        Developed using Python, Streamlit
        and Machine Learning.
    </p>

    <p>
        Academic Machine Learning Project |
        Version 1.0.0
    </p>

</div>
""")
