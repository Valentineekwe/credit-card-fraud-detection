import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="wide"
)

st.title("Credit Card Fraud Detection System")

st.write(
    "Enter transaction information to assess "
    "its predicted fraud risk."
)

artifact = joblib.load(
    "models/fraud_pipeline.joblib"
)

model = artifact["model"]

threshold = artifact["threshold"]

features = artifact["features"]

st.subheader("Transaction Information")

uploaded_file = st.file_uploader(
    "Upload transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    missing = set(features) - set(data.columns)
    extra = set(data.columns) - set(features)

    if missing or extra:
        st.error(
            f"Invalid columns. Missing: {list(missing)}. "
            f"Unexpected: {list(extra)}."
        )

    else:

        data = data[features]

        probabilities = model.predict_proba(data)[:, 1]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results = pd.DataFrame({
            "Fraud Probability": probabilities,
            "Prediction": predictions
        })

        st.subheader("Prediction Results")

        st.dataframe(results)

        fraud_count = int(predictions.sum())

        legitimate_count = int(
            len(predictions) - fraud_count
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Potential Fraud",
            fraud_count
        )

        col2.metric(
            "Legitimate Predictions",
            legitimate_count
        )

        st.warning(
            "These are model predictions, not confirmed "
            "fraud cases. Human review is required."
        )