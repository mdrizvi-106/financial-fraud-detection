# Financial Fraud Detection — Machine Learning Pipeline

## Problem
Credit card fraud costs financial institutions billions annually. 
Traditional rule-based systems are brittle and easily bypassed. 
This project builds a full ML pipeline to detect fraud with 
high precision — minimising false alarms while catching real threats.

## Data
- Dataset: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — ULB Machine Learning Group
- 284,807 real credit card transactions
- Extreme class imbalance: only 0.17% fraudulent

## Method
- Exploratory Data Analysis & class imbalance visualisation
- Baseline Logistic Regression vs Random Forest comparison
- SMOTE oversampling to handle extreme class imbalance
- Threshold tuning — precision vs recall tradeoff analysis
- Feature importance — identifying which PCA components drive fraud detection
- Business interpretation — cost of false negatives vs false positives

## Results

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.06 | 0.92 | 0.11 |
| Random Forest (balanced) | **0.96** | 0.76 | **0.85** |
| Random Forest (SMOTE) | 0.81 | 0.81 | 0.81 |

**Best model: Random Forest with class_weight='balanced'**
- 96% precision — only 3 false alarms per 56,864 transactions
- Lowering decision threshold from 0.5 → 0.3 increases recall to 82% with minimal precision loss
- Top predictive features: V14, V10, V4 (consistent with fraud detection literature)

## Business Relevance
A false negative (missed fraud) costs the company money. A false positive 
(blocking a legitimate transaction) damages customer trust. This model 
achieves 96% precision and 76% recall — meaning 76% of actual fraud is 
detected with very few false alarms.

Compared to rule-based systems, this model learns 30 feature interactions 
simultaneously, adapts to new fraud patterns when retrained, and has an 
adjustable threshold depending on the institution's risk appetite.

**Recommended next steps for production:**
- SMOTE + threshold tuning to push recall above 85%
- XGBoost or LightGBM for further performance gains
- Monthly retraining pipeline on new transaction data

## Tools & Skills
Python · Pandas · Scikit-learn · Imbalanced-learn · SMOTE · 
Random Forest · Logistic Regression · Precision/Recall Evaluation · 
Matplotlib · Seaborn
