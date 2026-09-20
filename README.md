
Financial institutions receive loan applications containing demographic, financial, credit-history and property-related information. Manually assessing every application can be time-consuming and may lead to inconsistent decisions. This project develops a machine-learning system that analyzes historical loan applications and predicts whether a new application is likely to be approved, while providing insights into the factors associated with loan approval.

# Loan Approval Prediction & Risk Analysis System

An end-to-end machine learning project that predicts whether a loan application
is likely to be approved using applicant demographic, financial, credit-history,
and property-related information.

## Project Structure

```text
loan-approval-prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── train_u6lujuX_CVtuZ9i.csv
│
├── models/
│   └── loan_approval_model.pkl
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── requirements.txt
├── .gitignore
└── README.md