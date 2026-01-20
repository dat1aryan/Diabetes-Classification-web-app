import streamlit as st
import pickle
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #020617;
}
h1 {
    text-align: center;
    color: #38bdf8;
    text-shadow: 0 0 18px #38bdf8;
}
.subtitle {
    text-align: center;
    color: #94a3b8;
    margin-bottom: 30px;
}
.card {
    background: #020617;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0 0 30px rgba(56,189,248,0.25);
    animation: fadeIn 1s ease-in-out;
}
.stButton>button {
    width: 100%;
    height: 3.2em;
    background: linear-gradient(90deg, #38bdf8, #6366f1);
    color: black;
    font-weight: bold;
    border-radius: 14px;
    transition: all 0.3s ease;
}
.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 25px #38bdf8;
}
.result-box {
    padding: 20px;
    border-radius: 15px;
    margin-top: 25px;
    animation: fadeIn 0.8s ease-in-out;
}
.high-risk {
    background: rgba(248,113,113,0.15);
    color: #f87171;
    text-shadow: 0 0 10px #f87171;
}
.low-risk {
    background: rgba(74,222,128,0.15);
    color: #4ade80;
    text-shadow: 0 0 10px #4ade80;
}
.footer {
    text-align: center;
    color: #64748b;
    margin-top: 40px;
    font-size: 14px;
}
@keyframes fadeIn {
    from {opacity: 0; transform: translateY(20px);}
    to {opacity: 1; transform: translateY(0);}
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL & SCALER ----------------
with open("diabetes_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("sc.pkl", "rb") as scaler_file:
    scaler = pickle.load(scaler_file)

# ---------------- HEADER ----------------
st.markdown("<h1>🩺 Diabetes Risk Predictor</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-powered medical decision support system</div>", unsafe_allow_html=True)

# ---------------- INPUT CARD ----------------
with st.container():
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", 0, 20, 0)
        glucose = st.number_input("Glucose (mg/dL)", 0.0, 300.0, 120.0)
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", 0.0, 200.0, 70.0)
        skin_thickness = st.number_input("Skin Thickness (mm)", 0.0, 100.0, 20.0)

    with col2:
        insulin = st.number_input("Insulin (µU/mL)", 0.0, 900.0, 80.0)
        bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
        age = st.number_input("Age", 1, 120, 25)

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- VALIDATION ----------------
invalid = glucose == 0 or bmi == 0 or blood_pressure == 0

if invalid:
    st.warning("⚠️ Glucose, BMI, and Blood Pressure cannot be zero.")

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict Diabetes Risk") and not invalid:

    features = np.array([[
        pregnancies, glucose, blood_pressure,
        skin_thickness, insulin, bmi, dpf, age
    ]], dtype=np.float64)

    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]

    probability = model.predict_proba(features_scaled)[0][1] * 100

    st.progress(int(probability))

    if prediction == 1:
        st.markdown(
            f"<div class='result-box high-risk'>"
            f"⚠️ <b>High Risk of Diabetes</b><br>"
            f"Estimated Probability: <b>{probability:.2f}%</b><br><br>"
            f"Recommendation: Consult a healthcare professional."
            f"</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='result-box low-risk'>"
            f"✅ <b>Low Risk of Diabetes</b><br>"
            f"Estimated Probability: <b>{probability:.2f}%</b><br><br>"
            f"Recommendation: Maintain a healthy lifestyle."
            f"</div>",
            unsafe_allow_html=True
        )

# ---------------- FOOTER ----------------
st.markdown(
    "<div class='footer'>Built by Aryan • Machine Learning + Streamlit</div>",
    unsafe_allow_html=True
)
