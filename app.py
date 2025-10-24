import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Stroke Info App", layout="centered")

st.set_page_config(page_title="Stroke Info App", layout="centered")

st.title("🧠 Stroke Information Explorer")

# Input Section
st.header("Enter Health Information")

age = st.slider("Age", 0, 100, 30)
hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x else "No")
heart_disease = st.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes" if x else "No")
avg_glucose_level = st.number_input("Average Glucose Level (mg/dL)", 50.0, 300.0, 100.0)
bmi = st.number_input("BMI", 10.0, 60.0, 25.0)

gender = st.selectbox("Gender", ["Male", "Female"])
ever_married = st.selectbox("Ever Married", ["Yes", "No"])
work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
smoking_status = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"])

# Display Entered Info
if st.button("Submit Info"):
    st.subheader("✅ Summary of Your Input")
    st.write({
        "Age": age,
        "Hypertension": "Yes" if hypertension else "No",
        "Heart Disease": "Yes" if heart_disease else "No",
        "Glucose Level": avg_glucose_level,
        "BMI": bmi,
        "Gender": gender,
        "Ever Married": ever_married,
        "Work Type": work_type,
        "Residence Type": residence_type,
        "Smoking Status": smoking_status
    })

    # Simple risk tip (not ML-based)
    st.subheader("💡 Health Tips (Not a Diagnosis)")
    if age > 60 or avg_glucose_level > 180 or bmi > 30:
        st.warning("Not in general healthy range. Values showing Possibility of brain stroke ")
    else:
        st.info("Your values appear in a general healthy range. Keep it up!")

# Optional: View dataset
st.sidebar.title("📊 Dataset Viewer")
if st.sidebar.checkbox("Show Training Dataset"):
    df = pd.read_csv("train.csv")
    st.sidebar.write(df.head())