import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="wide")

@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parents[1] / "models" / "loan_approval_model.pkl"
    return joblib.load(model_path)

model = load_model()

st.title("Loan Approval Prediction System")
st.write("Enter applicant details to predict whether the loan application is likely to be approved.")
st.divider()

with st.form("loan_form"):
    st.subheader("Applicant Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])

    with c2:
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["Yes", "No"])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    with c3:
        credit_history = st.selectbox(
            "Credit History", [1.0, 0.0],
            format_func=lambda x: "Good (1)" if x == 1.0 else "Poor (0)"
        )
        loan_term = st.number_input("Loan Term (months)", 12, 480, 360, 12)
        loan_amount = st.number_input("Loan Amount (in thousands)", 1.0, 1000.0, 150.0, 1.0)

    st.subheader("Financial Information")

    c1, c2 = st.columns(2)
    with c1:
        applicant_income = st.number_input("Applicant Income", 0.0, 1000000.0, 5000.0, 100.0)
    with c2:
        coapplicant_income = st.number_input("Coapplicant Income", 0.0, 1000000.0, 0.0, 100.0)

    submitted = st.form_submit_button("🔍 Predict Loan Approval", use_container_width=True)

if submitted:
    total_income = applicant_income + coapplicant_income

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
        "TotalIncome": total_income
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    c1, c2 = st.columns(2)

    with c1:
        if prediction == 1:
            st.success("✅ Loan Likely to be Approved")
        else:
            st.error("❌ Loan Likely to be Rejected")

    with c2:
        st.metric("Approval Probability", f"{probability:.1%}")

    with st.expander("View Applicant Details"):
        st.dataframe(input_data, use_container_width=True, hide_index=True)

    st.caption(
        "This prediction is based on patterns learned from historical data "
        "and should not be treated as a real lending decision."
    )

# to run the file enter :
# cd app
# streamlit run app.py