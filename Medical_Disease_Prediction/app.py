import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("models/disease_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.set_page_config(
    page_title="Medical Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Medical Disease Prediction System")
st.write("Predict the possibility of heart disease using Machine Learning.")

st.sidebar.header("Enter Patient Details")

age = st.sidebar.number_input("Age", 20, 100, 45)
sex = st.sidebar.selectbox("Gender", ["Male", "Female"])
cp = st.sidebar.selectbox("Chest Pain Type", [0,1,2,3])
trestbps = st.sidebar.number_input("Resting Blood Pressure", 80,200,120)
chol = st.sidebar.number_input("Cholesterol",100,600,200)
fbs = st.sidebar.selectbox("Fasting Blood Sugar >120 mg/dl",[0,1])
restecg = st.sidebar.selectbox("Rest ECG",[0,1,2])
thalach = st.sidebar.number_input("Maximum Heart Rate",70,220,150)
exang = st.sidebar.selectbox("Exercise Induced Angina",[0,1])
oldpeak = st.sidebar.number_input("Old Peak",0.0,10.0,1.0)
slope = st.sidebar.selectbox("Slope",[0,1,2])
ca = st.sidebar.selectbox("Major Vessels",[0,1,2,3,4])
thal = st.sidebar.selectbox("Thal",[0,1,2,3])

sex = 1 if sex == "Male" else 0

features = np.array([[age,sex,cp,trestbps,chol,fbs,
                      restecg,thalach,exang,oldpeak,
                      slope,ca,thal]])

features = scaler.transform(features)

if st.button("Predict Disease"):

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    if prediction == 1:
        st.error("⚠ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

    st.subheader("Prediction Probability")

    st.write(f"Healthy : **{probability[0]*100:.2f}%**")
    st.write(f"Disease : **{probability[1]*100:.2f}%**")

st.markdown("---")

st.write("Developed using Python, Scikit-Learn & Streamlit")