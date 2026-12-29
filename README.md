# Retail Credit Risk Classifier (Python)

## Overview
An end-to-end machine learning pipeline built to predict retail borrower Probability of Default (PD) on 32,581 credit bureau records (~21.8% default rate). Compares a **Logistic Regression** baseline against a **Gini-impurity Decision Tree** to evaluate the trade-off between catching defaults and avoiding false rejections.

## Methodology
* **Data Cleaning:** Removed duplicate records and impossible outliers (age > 100, employment length > 60 years), leaving 31,522 clean records. Imputed missing employment length and interest rate values using medians.
* **Preprocessing:** One-hot encoded categorical variables (`drop_first=True`), applied an 80/20 stratified train-test split, and standardized numerical features using `StandardScaler` fit strictly on training data.
* **Class Imbalance:** Applied `class_weight='balanced'` to penalize missed defaults (False Negatives), which carry higher dollar losses for lenders than false rejections.

## Model Results (Test Set: 6,305 Borrowers)

| Model | ROC-AUC | Default Recall | Default Precision | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.8751 | 79% | 56% | 82% |
| **Decision Tree (Gini, depth=5)** | **0.8856** | 75% | **72%** | **88%** |

## Key Visuals
![ROC Curve Comparison](roc_comparison.png)
![Decision Tree Splits](decision_tree.png)

## Business Takeaway
The Decision Tree achieved a stronger overall separation (**0.8856 AUC**) and significantly higher precision (**72% vs. 56%**), meaning it rejects far fewer creditworthy borrowers while still catching 75% of actual defaults. A lender could use the Logistic Regression model for maximum default capture (79% recall) or the Decision Tree to balance bad-debt prevention with loan volume.
