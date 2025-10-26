import streamlit as st
import numpy as np
import joblib

# Load the saved model and scaler
model = joblib.load('loan_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("🏦 Loan Approval Prediction App")

# User Input Fields
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married?", ["Yes", "No"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed?", ["Yes", "No"])
app_income = st.number_input("Applicant Income")
co_income = st.number_input("Co-Applicant Income")
loan_amount = st.number_input("Loan Amount")
loan_term = st.number_input("Loan Term (Days)")
credit_history = st.selectbox("Credit History (1 = Good, 0 = Bad)", [1, 0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# Encode categorical values exactly like training
gender = 1 if gender == "Male" else 0
married = 1 if married == "Yes" else 0
education = 1 if education == "Graduate" else 0
self_employed = 1 if self_employed == "Yes" else 0

# Property one-hot encoding
property_urban = 1 if property_area == "Urban" else 0
property_semiurban = 1 if property_area == "Semiurban" else 0

# Define dependents
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
dependents = 3 if dependents == "3+" else int(dependents)

# Arrange in correct order
input_data = np.array([[gender, married, education, self_employed,
                        dependents, app_income, co_income, loan_amount,
                        loan_term, credit_history, property_urban, property_semiurban]])

# Scaling input
input_scaled = scaler.transform(input_data)

# Predict Button
if st.button("Predict Loan Status"):
    prediction = model.predict(input_scaled)
    if prediction[0] == 1:
        st.success("Loan Approved!")
    else:
        st.error("❌Loan Not Approved!")
import streamlit as st

st.title("✅ Loan Approval Prediction UI Test")
st.write("If you are seeing this, UI is working perfectly! 🎯")
