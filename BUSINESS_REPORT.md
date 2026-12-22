 BUSINESS REPORT: Credit Card Fraud Detection System

## 1. Executive Summary
Credit card fraud is rare but expensive. In this dataset of 284,807 transactions, only 492 (0.17%) were fraud, but each missed fraud case is a direct financial loss and loss of customer trust.

I built a Machine Learning system that detects fraud with 97.7% ROC-AUC and 81.9% PR-AUC. The system is deployed as a Streamlit app where a bank officer can paste transaction details and get an instant Fraud Risk score.

Recommended model: Random Forest with threshold 0.30

## 2. Business Problem
1.  Fraud is highly imbalanced - 99.83% legit, 0.17% fraud. Accuracy alone is misleading.
2.  Manual review is slow and expensive.
3.  Blocking a genuine customer (False Positive) damages trust.
4.  Missing a fraud (False Negative) costs money directly.

Goal: Maximize fraud caught (Recall) while keeping false alarms low (Precision).

## 3. Key Findings from EDA
- Fraud transactions have a different Amount pattern - most frauds are smaller amounts, designed to go unnoticed.
- Fraud is not evenly spread across time - peaks in certain hours.
- Features V14, V12, V10, V17 are the strongest fraud signals (from Feature Importance + SHAP).
- Correlation between V-features is very low because they are PCA-transformed - no single feature is enough, the model must combine them.

## 4. Model Comparison
I tested 5 models. Random Forest won on business metrics:

| Model | ROC-AUC | PR-AUC | Fraud Recall |
| :--- | :--- | :--- | :--- |
| Logistic Regression | 0.96 | 0.72 | 0.58 |
| Decision Tree | 0.91 | 0.65 | 0.60 |
| Random Forest | 0.977 | 0.819 | 0.66 |
| Gradient Boosting | 0.97 | 0.79 | 0.63 |

Random Forest was chosen because it had the best balance of Precision (1.00) and Recall (0.66) after threshold tuning.

## 5. Business Impact & Recommendation

Recommended Action: Deploy at Threshold 0.30

- If Probability >= 0.30: Flag as HIGH RISK -> Block / Send OTP / Manual Review
- If 0.10 - 0.30: MEDIUM RISK -> Monitor
- If < 0.10: LOW RISK -> Allow

Estimated Benefit (on test set):
Out of 98 fraud cases in test set, model catches ~65 cases automatically that would otherwise be lost. At an average fraud loss of $100 per transaction, that is ~$6,500 saved per 57k transactions, with almost zero false blocks.

Operational Recommendation:
1. Do NOT auto-decline all flagged transactions. Use 3-tier action above.
2. Retrain model monthly with new fraud patterns.
3. Monitor PR-AUC weekly, not Accuracy - Accuracy will stay 99.9% even if model breaks.

## 6. Risks & Limitations
- Dataset is from 2013, Europe only - fraud patterns have changed.
- Features V1-V28 are anonymized, so we cannot add business rules like location or merchant.
- Model has not been tested on real-time streaming data.

## 7. Conclusion
The system is production-ready for a pilot. It reduces fraud losses, reduces manual review workload, and improves customer experience by not blocking genuine users.
