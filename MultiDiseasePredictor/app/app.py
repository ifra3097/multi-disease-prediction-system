import streamlit as st
import numpy as np
import pandas as pd
import joblib
from io import BytesIO

# ===========================================================
# BASIC PAGE CONFIG
# ===========================================================
st.set_page_config(page_title="Multi Disease Predictor", layout="centered")

st.title("🩺 Multi-Disease Prediction System")
st.write("Select a disease from the sidebar and enter parameters to predict.")


# ===========================================================
# LOAD MODELS & SCALERS
# ===========================================================
diabetes_model = joblib.load("C:\\Users\\DELL\\Desktop\\MultiDiseasePredictor\\models\\diabetes_model.joblib")
diabetes_scaler = joblib.load("C:\\Users\\DELL\\Desktop\\MultiDiseasePredictor\\models\\diabetes_scaler.joblib")

heart_model = joblib.load("C:\\Users\\DELL\\Desktop\\MultiDiseasePredictor\\models\\heart_model.joblib")
heart_scaler = joblib.load("C:\\Users\\DELL\\Desktop\\MultiDiseasePredictor\\models\\heart_scaler.joblib")

kidney_model = joblib.load("C:\\Users\\DELL\\Desktop\\MultiDiseasePredictor\\models\\kidney_model.joblib")
kidney_scaler = joblib.load("C:\\Users\\DELL\\Desktop\\MultiDiseasePredictor\\models\\kidney_scaler.joblib")

liver_model = joblib.load("C:\\Users\\DELL\\Desktop\\MultiDiseasePredictor\\models\\liver_clean_model.joblib")
liver_scaler = joblib.load("C:\\Users\\DELL\\Desktop\\MultiDiseasePredictor\\models\\liver_clean_scaler.joblib")


# ===========================================================
# POPUP REPORT GENERATOR WITH DOWNLOAD OPTION
# ===========================================================
def generate_report(title, inputs_dict, prediction_text):
    with st.popover(title):
        st.markdown("## 🧾 Prediction Report")
        st.markdown(f"### 🔍 Result: **{prediction_text}**")
        st.markdown("---")

        df = pd.DataFrame(inputs_dict, index=["Values"])
        st.table(df)

        st.warning("⚠️ This is an AI-based prediction. Consult a doctor for confirmation.")

        # -------- Generate Text Report for Download --------
        report_text = f"{title}\n\nPrediction: {prediction_text}\n\nInputs:\n"
        for key, val in inputs_dict.items():
            report_text += f"- {key}: {val}\n"

        buffer = BytesIO()
        buffer.write(report_text.encode())
        buffer.seek(0)

        st.download_button(
            label="📥 Download Report",
            data=buffer,
            file_name="Health_Report.txt",
            mime="text/plain"
        )


# ===========================================================
# SESSION STATE INITIALIZATION
# ===========================================================
for key in ["db_result", "db_inputs",
            "heart_result", "heart_inputs",
            "kidney_result", "kidney_inputs",
            "liver_result", "liver_inputs"]:
    if key not in st.session_state:
        st.session_state[key] = None


# ===========================================================
# SIDEBAR
# ===========================================================
disease = st.sidebar.selectbox(
    "Choose Disease",
    ["Diabetes", "Heart Disease", "Kidney Disease", "Liver Disease"]
)


# ===========================================================
# DIABETES PREDICTION
# ===========================================================
if disease == "Diabetes":
    st.header("Diabetes Prediction")

    Pregnancies = st.number_input("Pregnancies", 0, 20)
    Glucose = st.number_input("Glucose", 0, 200)
    BloodPressure = st.number_input("Blood Pressure", 0, 150)
    SkinThickness = st.number_input("Skin Thickness", 0, 100)
    Insulin = st.number_input("Insulin", 0, 400)
    BMI = st.number_input("BMI", 0.0, 80.0)
    DiabetesPedigree = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
    Age = st.number_input("Age", 1, 120)

    if st.button("Predict"):
        X = np.array([Pregnancies, Glucose, BloodPressure, SkinThickness,
                      Insulin, BMI, DiabetesPedigree, Age]).reshape(1, -1)
        X_scaled = diabetes_scaler.transform(X)
        y = diabetes_model.predict(X_scaled)[0]

        st.session_state.db_result = "Diabetes Detected" if y == 1 else "No Diabetes"
        st.session_state.db_inputs = {
            "Pregnancies": Pregnancies,
            "Glucose": Glucose,
            "Blood Pressure": BloodPressure,
            "Skin Thickness": SkinThickness,
            "Insulin": Insulin,
            "BMI": BMI,
            "Diabetes Pedigree": DiabetesPedigree,
            "Age": Age
        }

        st.success(st.session_state.db_result)

    if st.session_state.db_result and st.button("Generate Report"):
        generate_report(
            "Diabetes Prediction Report",
            st.session_state.db_inputs,
            st.session_state.db_result
        )


# ===========================================================
# HEART DISEASE PREDICTION
# ===========================================================
elif disease == "Heart Disease":
    st.header("Heart Disease Prediction")

    age = st.number_input("Age", 1, 120)
    sex = st.selectbox("Sex (1=Male, 0=Female)", [0, 1])
    cp = st.number_input("Chest Pain Type (0–3)", 0, 3)
    trestbps = st.number_input("Resting Blood Pressure", 80, 200)
    chol = st.number_input("Cholesterol", 100, 600)
    fbs = st.selectbox("Fasting Blood Sugar >120 mg/dl", [0, 1])
    thalach = st.number_input("Max Heart Rate", 70, 220)
    exang = st.selectbox("Exercise Induced Angina", [0, 1])
    oldpeak = st.number_input("Oldpeak", 0.0, 10.0)

    if st.button("Predict"):
        X = np.array([[age, sex, cp, trestbps, chol, fbs, thalach, exang, oldpeak]])
        X_scaled = heart_scaler.transform(X)
        y = heart_model.predict(X_scaled)[0]

        st.session_state.heart_result = "Heart Disease Detected" if y == 1 else "No Heart Disease"
        st.session_state.heart_inputs = {
            "Age": age, "Sex": sex, "Chest Pain": cp,
            "Resting BP": trestbps, "Cholesterol": chol,
            "Fasting Blood Sugar": fbs, "Max Heart Rate": thalach,
            "Exercise Angina": exang, "Oldpeak": oldpeak
        }

        st.success(st.session_state.heart_result)

    if st.session_state.heart_result and st.button("Generate Report"):
        generate_report(
            "Heart Disease Prediction Report",
            st.session_state.heart_inputs,
            st.session_state.heart_result
        )


# ===========================================================
# KIDNEY DISEASE PREDICTION
# ===========================================================
elif disease == "Kidney Disease":
    st.header("Kidney Disease Prediction")

    age = st.number_input("Age", 1, 120)
    bp = st.number_input("Blood Pressure", 50, 200)
    sg = st.number_input("Specific Gravity (1.005 - 1.025)", 1.000, 1.030)
    al = st.number_input("Albumin (0–5)", 0, 5)
    su = st.number_input("Sugar (0–5)", 0, 5)
    rbc = st.selectbox("RBC (0 = normal, 1 = abnormal)", [0, 1])
    bg = st.number_input("Blood Glucose", 50, 300)
    bu = st.number_input("Blood Urea", 5, 300)
    sc = st.number_input("Serum Creatinine", 0.1, 20.0)

    if st.button("Predict"):
        X = np.array([[age, bp, sg, al, su, rbc, bg, bu, sc]])
        X_scaled = kidney_scaler.transform(X)
        y = kidney_model.predict(X_scaled)[0]

        st.session_state.kidney_result = "Kidney Disease Detected" if y == 1 else "No Kidney Disease"
        st.session_state.kidney_inputs = {
            "Age": age, "Blood Pressure": bp, "Specific Gravity": sg,
            "Albumin": al, "Sugar": su, "RBC": rbc,
            "Blood Glucose": bg, "Blood Urea": bu, "Serum Creatinine": sc
        }

        st.success(st.session_state.kidney_result)

    if st.session_state.kidney_result and st.button("Generate Report"):
        generate_report(
            "Kidney Disease Prediction Report",
            st.session_state.kidney_inputs,
            st.session_state.kidney_result
        )


# ===========================================================
# LIVER DISEASE PREDICTION
# ===========================================================
elif disease == "Liver Disease":
    st.header("Liver Disease Prediction")

    age = st.number_input("Age", 1, 120)
    gender = st.selectbox("Gender (1=Male, 0=Female)", [0, 1])
    tb = st.number_input("Total Bilirubin", 0.0, 20.0)
    db = st.number_input("Direct Bilirubin", 0.0, 20.0)
    alkphos = st.number_input("Alkaline Phosphotase", 50, 3000)
    sgpt = st.number_input("SGPT", 1, 500)
    sgot = st.number_input("SGOT", 1, 500)
    totprot = st.number_input("Total Proteins", 1.0, 10.0)
    alb = st.number_input("Albumin", 1.0, 6.0)
    ag = st.number_input("A/G Ratio", 0.0, 3.0)

    if st.button("Predict"):
        X = np.array([[age, gender, tb, db, alkphos, sgpt, sgot, totprot, alb, ag]])
        X_scaled = liver_scaler.transform(X)
        y = liver_model.predict(X_scaled)[0]

        st.session_state.liver_result = "Liver Disease Detected" if y == 1 else "No Liver Disease"
        st.session_state.liver_inputs = {
            "Age": age, "Gender": gender, "Total Bilirubin": tb,
            "Direct Bilirubin": db, "Alkaline Phosphotase": alkphos,
            "SGPT": sgpt, "SGOT": sgot, "Total Proteins": totprot,
            "Albumin": alb, "A/G Ratio": ag
        }

        st.success(st.session_state.liver_result)

    if st.session_state.liver_result and st.button("Generate Report"):
        generate_report(
            "Liver Disease Prediction Report",
            st.session_state.liver_inputs,
            st.session_state.liver_result
        )
