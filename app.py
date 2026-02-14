import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report

# Title
st.title("ML Assignment 2 - Breast Cancer Classification")

st.write("Upload dataset and choose a model to see evaluation results.")

# Load metrics table
st.subheader("Model Comparison Metrics Table")
metrics_df = pd.read_csv("metrics.csv")
st.dataframe(metrics_df)

# Dropdown for model selection
model_name = st.selectbox(
    "Select a Model",
    [
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
        "Random Forest",
        "XGBoost"
    ]
)

# Upload dataset
uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)

    X = data.drop("target", axis=1)
    y = data["target"]

    # Load selected model
    model = joblib.load(f"model/{model_name}.pkl")

    # Predict
    y_pred = model.predict(X)

    # Output
    st.subheader("Classification Report")
    st.text(classification_report(y, y_pred))

    st.subheader("Confusion Matrix")
    st.write(confusion_matrix(y, y_pred))

    st.success("Done! Model evaluated successfully ✅")
st.subheader("Download Sample Test Data")

with open("test_data.csv", "rb") as file:
    st.download_button(
        label="Download Test Data CSV",
        data=file,
        file_name="test_data.csv",
        mime="text/csv"
    )
