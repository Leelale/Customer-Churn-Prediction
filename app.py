import gc
import base64
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import RobustScaler, OrdinalEncoder
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib
import os

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="Telco Customer Churn Prediction", layout="wide")
st.title("📊 Telco Customer Churn Prediction")

st.markdown("""
Customer churn refers to customers leaving a telecom service.
This app predicts whether a customer is likely to **Churn** or **Not Churn**.
""")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
df_churn = pd.read_csv("dataset/Telco-Customer-Churn-dataset-cleaned.csv")
df_train = pd.read_csv("dataset/Telco-Customer-Churn-dataset-Train.csv", index_col=0)
df_test = pd.read_csv("dataset/Telco-Customer-Churn-dataset-Test.csv", index_col=0)

st.subheader("Dataset Overview")
st.write(f"Rows: {df_churn.shape[0]} | Columns: {df_churn.shape[1]}")
st.dataframe(df_churn.head())

# -------------------------------------------------
# DOWNLOAD DATASET
# -------------------------------------------------
@st.cache_data
def download_dataset(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="churn_data.csv">Download Dataset</a>'

st.markdown(download_dataset(df_churn), unsafe_allow_html=True)

# -------------------------------------------------
# BINNING FUNCTION
# -------------------------------------------------
def binning(feature, value):
    bins = np.linspace(df_churn[feature].min(), df_churn[feature].max(), 4)
    if value <= bins[1]:
        return "Low"
    elif value <= bins[2]:
        return "Medium"
    else:
        return "High"

# Add binned columns
for df in [df_train, df_test]:
    df['tenure-binned'] = df['tenure'].apply(lambda x: binning('tenure', x))
    df['MonthlyCharges-binned'] = df['MonthlyCharges'].apply(lambda x: binning('MonthlyCharges', x))
    df['TotalCharges-binned'] = df['TotalCharges'].apply(lambda x: binning('TotalCharges', x))

# -------------------------------------------------
# FEATURE PREPROCESSING
# -------------------------------------------------
feature_cols = df_train.drop("Churn", axis=1).columns.tolist()
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = list(set(feature_cols) - set(num_cols))

# XGBoost feature list (exclude binned columns)
feature_cols_xgb = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges"
]

# Fit encoder and scaler on training data
encoder = OrdinalEncoder()
df_train[cat_cols] = encoder.fit_transform(df_train[cat_cols])

scaler = RobustScaler()
df_train[num_cols] = scaler.fit_transform(df_train[num_cols])

# -------------------------------------------------
# DATA TRANSFORMATION FUNCTION
# -------------------------------------------------
def transform_data(df, model_name="other"):
    X = df.copy()
    X[cat_cols] = encoder.transform(X[cat_cols])
    X[num_cols] = scaler.transform(X[num_cols])
    
    if model_name.lower() == "xgboost":
        return X[feature_cols_xgb]
    else:
        return X[feature_cols]

# -------------------------------------------------
# MODEL SELECTION
# -------------------------------------------------
st.sidebar.header("Model Selection")

classifier_name = st.sidebar.selectbox(
    "Choose Classifier",
    ("Logistic Regression", "Random Forest", "XGBoost")
)

def get_classifier(name):
    if name == "Logistic Regression":
        return joblib.load("models/model_logreg.pkl")
    elif name == "Random Forest":
        return joblib.load("models/model_rf.pkl")
    else:  # XGBoost
        if os.path.exists("models/model_xgb.pkl"):
            return joblib.load("models/model_xgb.pkl")
        else:
            st.warning("XGBoost model file not found. Training default model...")
            X_train = transform_data(df_train, model_name="xgboost")
            y_train = df_train["Churn"].values
            xgb_model = XGBClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                use_label_encoder=False,
                eval_metric='logloss'
            )
            xgb_model.fit(X_train, y_train)
            os.makedirs("models", exist_ok=True)
            joblib.dump(xgb_model, "models/model_xgb.pkl")
            return xgb_model

clf = get_classifier(classifier_name)

# -------------------------------------------------
# PREDICTION FUNCTION
# -------------------------------------------------
def make_prediction(X):
    return clf.predict_proba(X)[:, 1]

# -------------------------------------------------
# MODEL EVALUATION
# -------------------------------------------------
if st.sidebar.button("Performance on Test Dataset"):
    if classifier_name.lower() == "xgboost":
        X_test_transformed = transform_data(df_test, model_name="xgboost")
    else:
        X_test_transformed = transform_data(df_test)
        
    y_test = df_test["Churn"].values
    y_prob = make_prediction(X_test_transformed)
    y_pred = (y_prob >= 0.5).astype(int)

    st.subheader("📈 Model Evaluation")
    st.write("Accuracy :", round(accuracy_score(y_test, y_pred), 3))
    st.write("Recall   :", round(recall_score(y_test, y_pred), 3))
    st.write("ROC-AUC  :", round(roc_auc_score(y_test, y_prob), 3))

    cm = confusion_matrix(y_test, y_pred)
    st.write("Confusion Matrix")
    st.dataframe(cm)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    st.pyplot(plt)

# -------------------------------------------------
# RANDOM CUSTOMER PREDICTION
# -------------------------------------------------
if st.sidebar.button("Prediction on Random Test Customer"):
    sample = df_test.sample(1)
    if classifier_name.lower() == "xgboost":
        X_sample = transform_data(sample, model_name="xgboost")
    else:
        X_sample = transform_data(sample)
    prob = make_prediction(X_sample)[0]

    st.subheader("🎯 Random Customer Prediction")
    st.write("Status:", "Churned" if prob > 0.5 else "Not Churned")
    st.write("Probability:", round(prob, 2))
    st.dataframe(sample)

# -------------------------------------------------
# USER INPUT
# -------------------------------------------------
st.sidebar.header("Manual Customer Input")

def user_input_features():
    gender = st.sidebar.selectbox("Gender", ("Male", "Female"))
    senior = st.sidebar.selectbox("Senior Citizen", ("Yes", "No"))
    partner = st.sidebar.selectbox("Partner", ("Yes", "No"))
    dependents = st.sidebar.selectbox("Dependents", ("Yes", "No"))

    phone_service = st.sidebar.selectbox("Phone Service", ("Yes", "No"))
    multiple_lines = st.sidebar.selectbox("Multiple Lines", ("Yes", "No", "No phone service"))

    internet_service = st.sidebar.selectbox("Internet Service", ("DSL", "Fiber optic", "No"))
    online_security = st.sidebar.selectbox("Online Security", ("Yes", "No", "No internet service"))
    online_backup = st.sidebar.selectbox("Online Backup", ("Yes", "No", "No internet service"))
    device_protection = st.sidebar.selectbox("Device Protection", ("Yes", "No", "No internet service"))
    tech_support = st.sidebar.selectbox("Tech Support", ("Yes", "No", "No internet service"))
    streaming_tv = st.sidebar.selectbox("Streaming TV", ("Yes", "No", "No internet service"))
    streaming_movies = st.sidebar.selectbox("Streaming Movies", ("Yes", "No", "No internet service"))

    contract = st.sidebar.selectbox("Contract", ("Month-to-month", "One year", "Two year"))
    paperless_billing = st.sidebar.selectbox("Paperless Billing", ("Yes", "No"))

    payment_method = st.sidebar.selectbox(
        "Payment Method",
        ("Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)")
    )

    tenure = st.sidebar.slider("Tenure (Months)", 0, 72, 12)
    monthly = st.sidebar.slider("Monthly Charges", 20.0, 120.0, 50.0)
    total = st.sidebar.slider("Total Charges", monthly * tenure, monthly * tenure + 100)

    return pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [1 if senior == "Yes" else 0],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly],
        "TotalCharges": [total],
        # Binned columns
        "tenure-binned": [binning("tenure", tenure)],
        "MonthlyCharges-binned": [binning("MonthlyCharges", monthly)],
        "TotalCharges-binned": [binning("TotalCharges", total)]
    })

input_df = user_input_features()
if classifier_name.lower() == "xgboost":
    input_df_transformed = transform_data(input_df, model_name="xgboost")
else:
    input_df_transformed = transform_data(input_df)

# -------------------------------------------------
# FINAL PREDICTION
# -------------------------------------------------
if st.sidebar.button("Predict"):
    prob = make_prediction(input_df_transformed)[0]
    st.subheader("🔍 Prediction Result")
    st.write("Customer Status:", "Churned" if prob > 0.5 else "Not Churned")
    st.write("Churn Probability:", round(prob, 2))
    st.dataframe(input_df)
