Credit Card Fraud Detection System

An end-to-end Machine Learning system that detects fraudulent credit card transactions in real-time, with a Streamlit web app for live prediction.

Business Problem
Banks lose millions to card fraud. Only 0.17% of transactions are fraud, so normal models miss them. This system catches fraud early while keeping false alarms low, so genuine customers are not blocked.

 Dataset
- Source: Kaggle - Credit Card Fraud Detection (European cardholders, Sept 2023)
- Rows: 284,807 transactions
- Fraud cases: 492 (0.172%)
- Features: Time, Amount, V1-V28 (PCA anonymized), Class (0 = Legit, 1 = Fraud)
- Split: 80% Train (227,846) / 20% Test (56,961) - Stratified

Methodology
1. EDA - Class imbalance, Amount & Time distribution, Correlation Matrix
2. Feature Engineering - `Amount_Log`, `Time_Hour`, `Amount_Category` (Low/Medium/High)
3. Scaling - StandardScaler on Time & Amount
4. Models Compared - Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost
5. Handling Imbalance - `class_weight='balanced'` + Threshold Tuning (not just 0.5)
6. Explainability - Feature Importance + SHAP values
7. Deployment - Streamlit App + Saved Pipeline with Joblib

Results - Best Model: Random Forest (Threshold = 0.30)

| Metric | Score |
| :--- | :--- |
| Accuracy | 99.97% |
| ROC-AUC | 0.977 |
| PR-AUC | 0.819 |
| Fraud Precision | 1.00 |
| Fraud Recall | 0.66 |
| Fraud F1-Score | 0.80 |

Why Threshold 0.30 and not 0.50?
At 0.50 the model was too strict and missed fraud. At 0.30 we catch more fraud cases with almost no extra false alarms. This is the best business trade-off.

Top Fraud Signals: V14, V12, V10, V17, V4

 How To Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
