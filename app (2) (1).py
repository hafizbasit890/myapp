import streamlit as st
import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer

# Load trained model
model = joblib.load("model.pkl")

# Load dataset for feature names
data = load_breast_cancer()
feature_names = data.feature_names

st.set_page_config(page_title="Breast Cancer Prediction", layout="wide")

st.title("🩺 Breast Cancer Prediction App")
st.write("Enter tumor feature values to predict cancer type.")

# Sidebar inputs
st.sidebar.header("Input Features")

input_features = []
for feature in feature_names:
    value = st.sidebar.number_input(
        feature,
        min_value=0.0,
        value=0.0
    )
    input_features.append(value)

# Convert to numpy array
input_array = np.array(input_features).reshape(1, -1)

# Prediction
if st.button("🔍 Predict"):
    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)

    if prediction == 0:
        st.error("⚠️ Prediction: Malignant (Cancerous)")
    else:
        st.success("✅ Prediction: Benign (Non-Cancerous)")

    st.subheader("Prediction Probability")
    st.write(f"Malignant: {probability[0][0]:.2f}")
    st.write(f"Benign: {probability[0][1]:.2f}")
