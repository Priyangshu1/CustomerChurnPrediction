# Customer Churn Prediction System Using Machine Learning

## 1. Project Overview

The **Customer Churn Prediction System** is a machine-learning-based web application designed to identify customers who are likely to discontinue a company's services.

The system analyzes customer information, predicts the probability of churn, compares machine learning models, and provides customer retention recommendations.

The application is developed using Python and Streamlit.

## 2. Project Objectives

- Analyze customer data to identify churn patterns.
- Perform data preprocessing and exploratory data analysis.
- Build and evaluate machine learning models.
- Predict the probability of customer churn.
- Identify high-risk customers.
- Generate customer retention recommendations.
- Display results through an interactive dashboard.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Plotly | Interactive charts |
| Scikit-learn | Machine learning |
| Streamlit | Web application |
| Joblib | Model serialization |
| Jupyter Notebook | Data analysis and experimentation |

## 4. Dataset Description

The project uses the **Telco Customer Churn Dataset**.

- Total records: 7,043 customers
- Original features: 21 columns
- Target variable: Churn
- Churned customers: 1,869
- Retained customers: 5,174
- Churn rate: 26.54%

The dataset contains information about customer demographics, services, contracts, payment methods, tenure and monthly charges.

## 5. Machine Learning Models

Two machine learning algorithms are used for comparison:

### Logistic Regression
A classification algorithm used to estimate the probability of customer churn.

### Random Forest
An ensemble learning algorithm that combines multiple decision trees to make predictions.

The models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 6. Application Features

### Home Dashboard
Displays an overview of the project, dataset information and customer churn statistics.

### Customer Prediction
Allows users to enter customer details and predict whether the customer is likely to churn.

### Customer Analytics
Displays customer statistics and visualizations to understand churn patterns.

### ML Model Comparison
Compares Logistic Regression and Random Forest performance using evaluation metrics and charts.

### Customer Risk Analysis
Identifies high-risk customers, displays churn probabilities and generates retention recommendations.

## 7. Project Structure

```text
CustomerChurnPrediction/
│
├── Home.py
├── requirements.txt
├── .gitignore
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── model/
│   ├── churn_model.pkl
│   ├── logistic_regression_model.pkl
│   ├── random_forest_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│   ├── 01_Data_Preprocessing.ipynb
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Machine_Learning_Model_Building.ipynb
│   ├── 04_Model_Evaluation.ipynb
│   ├── 05_Customer_Churn_Prediction.ipynb
│   └── 06_Final_Results_and_Conclusion.ipynb
│
├── pages/
│   ├── 2_Customer_Prediction.py
│   ├── 3_Customer_Analytics.py
│   ├── 4_ML_Model_Comparison.py
│   └── 5_Customer_Risk_Analysis.py
│
├── reports/
├── results/
├── screenshots/
└── src/
    └── train.py
```

## 8. Installation and Execution

### Step 1: Install Python

Install Python on your computer.

### Step 2: Install Required Libraries

Open the terminal inside the project directory and run:

```bash
pip install -r requirements.txt
```

### Step 3: Run the Application

Execute:

```bash
streamlit run Home.py
```

### Step 4: Open the Application

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## 9. Model Evaluation Results

The following results were obtained during the model evaluation experiments:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 80.70% | 78.64% |
| Precision | 65.84% | 62.37% |
| Recall | 56.68% | 49.20% |
| F1-score | 60.92% | 55.01% |

Logistic Regression achieved a higher F1-score in these experiments.

## 10. Future Scope

- Integrate real-time customer data.
- Improve prediction performance through advanced algorithms.
- Develop automated customer retention campaigns.
- Add customer segmentation.
- Deploy the application on a cloud platform.
- Integrate a database for storing customer information.

## 11. Conclusion

The Customer Churn Prediction System demonstrates how machine learning can be applied to customer retention problems.

It combines data preprocessing, exploratory data analysis, model training, evaluation and prediction in an interactive web application.

The system helps identify customers at risk of leaving and provides useful information that can support business retention strategies.

---

**Project Title:** Customer Churn Prediction System Using Machine Learning

**Programming Language:** Python

**Application Framework:** Streamlit