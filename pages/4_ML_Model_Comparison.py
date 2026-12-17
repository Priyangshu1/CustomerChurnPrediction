
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

st.set_page_config(
    page_title="ML Model Comparison",
    page_icon="🤖",
    layout="wide"
)

st.title("Machine Learning Model Comparison")
st.write("Evaluation of customer churn prediction algorithms.")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(
        "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

df = load_data()

df.drop("customerID", axis=1, inplace=True)
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

X = df.drop("Churn", axis=1)
y = df["Churn"].map({"No": 0, "Yes": 1})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

num_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns

cat_cols = X.select_dtypes(
    include=["object"]
).columns

# Preprocessing function
def create_preprocessor():

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ])

# Machine learning algorithms
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

results = {}
trained_models = {}

# Train and evaluate
for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    results[name] = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test, probabilities
        )
    }

    trained_models[name] = pipeline

# Display performance
st.header("1. Model Performance")

results_df = pd.DataFrame(results).T

st.dataframe(
    results_df.style.format("{:.4f}"),
    use_container_width=True
)

# Performance chart
st.header("2. Performance Comparison")

fig, ax = plt.subplots(figsize=(10, 5))

results_df.plot(
    kind="bar",
    ax=ax,
    width=0.8
)

ax.set_title("ML Algorithm Performance Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("Machine Learning Algorithms")
ax.set_ylim(0, 1)

ax.legend(
    title="Evaluation Metrics",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.xticks(rotation=0)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# Best model by F1 score
best_name = results_df["F1 Score"].idxmax()

st.success(
    f"Best model by F1 Score: {best_name}"
)

st.write(
    "F1 Score balances precision and recall. "
    "Recall is also important because missing a customer "
    "who will churn can be costly."
)

# Confusion matrices
st.header("3. Confusion Matrix")

col1, col2 = st.columns(2)

for (name, model), col in zip(
    trained_models.items(), [col1, col2]
):
    with col:

        predictions = model.predict(X_test)

        cm = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        )

        fig, ax = plt.subplots()

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Retained", "Churned"]
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False
        )

        ax.set_title(name)

        st.pyplot(fig)
        plt.close(fig)

# Random Forest feature importance
st.header("4. Important Churn Factors")

rf_model = trained_models["Random Forest"]

feature_names = (
    rf_model.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance = (
    rf_model.named_steps["classifier"]
    .feature_importances_
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance", ascending=False
).head(15)

fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

ax.set_xlabel("Feature Importance")
ax.set_title("Top 15 Important Features")
ax.invert_yaxis()

st.pyplot(fig)
plt.close(fig)

st.dataframe(
    importance_df,
    use_container_width=True
)

st.header("5. Project Conclusion")

st.write(f"""
The two machine learning algorithms were evaluated
using the same training and testing dataset.

The best model by F1 Score is: {best_name}.

The Random Forest feature importance chart shows
which input variables contributed most to its predictions.
""")

st.success("Model evaluation completed successfully!")
