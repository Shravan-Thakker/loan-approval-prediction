from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "loan_approval_model.pkl"


def load_model():
    return joblib.load(MODEL_PATH)


def predict_loan(applicant_data):
    model = load_model()

    data = pd.DataFrame([applicant_data])

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    return {
        "prediction": "Approved" if prediction == 1 else "Rejected",
        "approval_probability": float(probability)
    }