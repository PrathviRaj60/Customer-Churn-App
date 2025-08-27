import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load saved model, scaler, and encoders
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoders.pkl")

# Load dataset for plotting reference (safe relative path)
base_dir = os.path.dirname(__file__)
data_path = os.path.join(base_dir, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")

df = pd.read_csv(data_path)
df = df.drop('customerID', axis=1)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna()

# Sidebar - User Input
st.sidebar.header("Customer Details")
def user_input_features():
    data = {}
    data['gender'] = st.sidebar.selectbox("Gender", df['gender'].unique())
    data['SeniorCitizen'] = st.sidebar.selectbox("Senior Citizen", df['SeniorCitizen'].unique())
    data['Partner'] = st.sidebar.selectbox("Partner", df['Partner'].unique())
    data['Dependents'] = st.sidebar.selectbox("Dependents", df['Dependents'].unique())
    data['tenure'] = st.sidebar.slider("Tenure (months)", int(df['tenure'].min()), int(df['tenure'].max()), 12)
    data['PhoneService'] = st.sidebar.selectbox("Phone Service", df['PhoneService'].unique())
    data['MultipleLines'] = st.sidebar.selectbox("Multiple Lines", df['MultipleLines'].unique())
    data['InternetService'] = st.sidebar.selectbox("Internet Service", df['InternetService'].unique())
    data['OnlineSecurity'] = st.sidebar.selectbox("Online Security", df['OnlineSecurity'].unique())
    data['OnlineBackup'] = st.sidebar.selectbox("Online Backup", df['OnlineBackup'].unique())
    data['DeviceProtection'] = st.sidebar.selectbox("Device Protection", df['DeviceProtection'].unique())
    data['TechSupport'] = st.sidebar.selectbox("Tech Support", df['TechSupport'].unique())
    data['StreamingTV'] = st.sidebar.selectbox("Streaming TV", df['StreamingTV'].unique())
    data['StreamingMovies'] = st.sidebar.selectbox("Streaming Movies", df['StreamingMovies'].unique())
    data['Contract'] = st.sidebar.selectbox("Contract Type", df['Contract'].unique())
    data['PaperlessBilling'] = st.sidebar.selectbox("Paperless Billing", df['PaperlessBilling'].unique())
    data['PaymentMethod'] = st.sidebar.selectbox("Payment Method", df['PaymentMethod'].unique())
    data['MonthlyCharges'] = st.sidebar.slider("Monthly Charges", float(df['MonthlyCharges'].min()), float(df['MonthlyCharges'].max()), 50.0)
    data['TotalCharges'] = st.sidebar.slider("Total Charges", float(df['TotalCharges'].min()), float(df['TotalCharges'].max()), 50.0)
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# Encode categorical features using saved encoders
for col in input_df.columns:
    if col in encoders:
        input_df[col] = encoders[col].transform(input_df[col])

# Scale numeric features
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
input_df[numeric_features] = scaler.transform(input_df[numeric_features])

# Prediction
prediction = model.predict(input_df)[0]
prediction_proba = model.predict_proba(input_df)[0][1]

# Display results
st.title("📊 Customer Churn Prediction App")
st.subheader("Predict whether a customer will churn based on their details.")

status_color = "green" if prediction == 0 else "red"
status_text = "No Churn" if prediction == 0 else "Churn"
st.markdown(f"<h2 style='color:{status_color}'>{status_text}</h2>", unsafe_allow_html=True)
st.write(f"Churn Probability: {prediction_proba*100:.2f}%")

# --- Visuals ---
st.subheader("📈 Customer in Context")

fig, axes = plt.subplots(1, 3, figsize=(18,5))

# Churn count
sns.countplot(x='Churn', data=df, ax=axes[0])
axes[0].set_title("Churn vs Non-Churn Customers")
axes[0].axvline(x=prediction, color='red', linestyle='--', label="Your Customer")
axes[0].legend()

# MonthlyCharges distribution
sns.histplot(df['MonthlyCharges'], bins=30, ax=axes[1])
axes[1].set_title("Monthly Charges Distribution")
axes[1].axvline(x=input_df['MonthlyCharges'][0], color='red', linestyle='--', label="Your Customer")
axes[1].legend()

# Tenure vs Churn
sns.boxplot(x='Churn', y='tenure', data=df, ax=axes[2])
axes[2].set_title("Tenure vs Churn")
axes[2].scatter(prediction, input_df['tenure'][0], color='red', s=100, label="Your Customer")
axes[2].legend()

st.pyplot(fig)

# --- Dataset credit ---
st.sidebar.markdown("---")
st.sidebar.caption("Dataset Source: IBM Sample Dataset (Telco Customer Churn) via Kaggle.")
