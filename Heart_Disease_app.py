import pandas as pd
import streamlit as st
import joblib
from pathlib import Path

# ---------------- PAGE CONFIGURATION ----------------
st.markdown("""
<style>

/* Main background */
.stApp {
    background: #F4F8FC;
}

/* Main title */
.main-title {
    color: #123B60 !important;
    font-size: 40px;
    font-weight: 800;
    text-align: center;
}

/* Subtitle */
.subtitle {
    color: #526579 !important;
    text-align: center;
    font-size: 17px;
}

/* All headings */
h1, h2, h3 {
    color: #153B60 !important;
}

/* Information cards */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Form container */
[data-testid="stForm"] {
    background: #FFFFFF;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #DCE5EF;
    box-shadow: 0 4px 15px rgba(20, 50, 80, 0.06);
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #153B60 !important;
    font-weight: 600;
}

/* Dropdown fields */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #153B60 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 9px;
}

/* Number input */
div[data-baseweb="input"] input {
    background-color: #FFFFFF !important;
    color: #153B60 !important;
}

/* Slider labels */
[data-testid="stSlider"] {
    color: #153B60 !important;
}

/* Predict button */
div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #087E8B, #10A6A0);
    color: white !important;
    font-weight: 700;
    font-size: 18px;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    border: none;
}

/* Button hover */
div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #066B75;
    color: white !important;
}

/* Prediction alerts */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Footer */
.footer {
    color: #526579 !important;
    text-align: center;
    padding: 20px;
}

/* Divider */
hr {
    border-color: #D5DEE8;
}

</style>
""", unsafe_allow_html=True)


# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FB;
}

/* All normal text */
.stApp p,
.stApp label,
.stApp span,
.stMarkdown {
    color: #263445;
}

/* Headings */
h1, h2, h3 {
    color: #153B60 !important;
    font-weight: 800 !important;
}

/* Main title */
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #153B60 !important;
    text-align: center;
}

/* Subtitle */
.subtitle {
    color: #526579 !important;
    text-align: center;
    font-size: 16px;
}

/* Metric labels and values */
[data-testid="stMetricLabel"] {
    color: #334155 !important;
}

[data-testid="stMetricValue"] {
    color: #087E8B !important;
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #153B60 !important;
    font-weight: 600;
}

/* Buttons */
div.stButton > button {
    background-color: #087E8B;
    color: white !important;
    border-radius: 10px;
    height: 48px;
    font-size: 18px;
    font-weight: bold;
    border: none;
}

/* Prediction result */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Footer */
.footer {
    text-align: center;
    color: #526579 !important;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

BASE_DIR = Path(__file__).resolve().parent

try:
    model = joblib.load(BASE_DIR / "knn_heart_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    expected_columns = joblib.load(BASE_DIR / "columns.pkl")

except FileNotFoundError as e:
    st.error(f"Required model file not found: {e.filename}")
    st.stop()

# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">❤️ Heart Disease Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Heart Health Analysis</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- INFORMATION CARDS ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.info("🧠 **ML Model**\n\nK-Nearest Neighbors")

with col2:
    st.info("📊 **Analysis**\n\nHealth Feature Analysis")

with col3:
    st.info("⚡ **Prediction**\n\nInstant Model Output")

st.write("")

# ---------------- USER INPUT FORM ----------------

st.markdown(
    '<div class="section-title">👤 Personal Information</div>',
    unsafe_allow_html=True
)

with st.form("heart_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age (Years)", 18, 100, 40)
        sex = st.selectbox("Gender", ["M", "F"])
        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"]
        )
        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=250,
            value=120
        )
        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=0,
            max_value=600,
            value=200
        )

    with col2:
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"]
        )

        max_hr = st.slider("Maximum Heart Rate", 60, 220, 150)

        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            ["Y", "N"]
        )

        oldpeak = st.slider(
            "Oldpeak (ST Depression)",
            0.0, 6.0, 1.0, 0.1
        )

    st.markdown("### 📈 Additional Heart Information")

    st_slope = st.selectbox(
        "ST Slope",
        ["Up", "Flat", "Down"]
    )

    submitted = st.form_submit_button("🔍 Predict Heart Disease")


# ---------------- PREDICTION ----------------

if submitted:

    # Initialize all trained features with zero
    input_values = {
        col: 0 for col in expected_columns
    }

    # Numerical features
    numerical_values = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak
    }

    input_values.update({
        col: value
        for col, value in numerical_values.items()
        if col in input_values
    })

    # Categorical features
    categorical_values = [
        "Sex_" + sex,
        "ChestPainType_" + chest_pain,
        "RestingECG_" + resting_ecg,
        "ExerciseAngina_" + exercise_angina,
        "ST_Slope_" + st_slope
    ]

    for col in categorical_values:
        if col in input_values:
            input_values[col] = 1

    # Create DataFrame in exact training column order
    input_df = pd.DataFrame(
        [input_values],
        columns=expected_columns
    )

    try:
        # Scale input data
        scaled_input = scaler.transform(input_df)

        # Make prediction
        prediction = model.predict(scaled_input)[0]

        st.divider()
        st.markdown("## 📋 Prediction Result")

        if prediction == 1:

            st.error(
                "⚠️ Model Prediction: Heart Disease Detected"
            )

            st.warning(
                "The model has classified the provided "
                "information as the positive class."
            )

        else:

            st.success(
                "✅ Model Prediction: Heart Disease Not Detected"
            )

            st.info(
                "The model has classified the provided "
                "information as the negative class."
            )

        # Model probability (if supported)
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(scaled_input)[0]

            classes = list(model.classes_)

            if 1 in classes:
                probability = probabilities[classes.index(1)]

                st.metric(
                    "Model-estimated positive-class probability",
                    f"{probability * 100:.2f}%"
                )

    except Exception as e:
        st.error(f"Prediction Error: {e}")

# ================= PREMIUM FOOTER =================

st.html("""
<style>

.premium-footer {
    background: linear-gradient(135deg, #102A43 0%, #087E8B 100%);
    padding: 45px 25px 25px;
    border-radius: 22px;
    margin-top: 50px;
    text-align: center;
    box-shadow: 0 10px 30px rgba(0,0,0,0.15);
}

/* Project title */
.footer-title {
    color: #FFFFFF !important;
    font-size: 30px;
    font-weight: 800;
    margin-bottom: 14px;
    letter-spacing: 0.5px;
}

/* Description */
.footer-description {
    color: #FFFFFF !important;
    font-size: 16px;
    line-height: 1.9;
}

/* Developer name */
.footer-name {
    color: #A7F3D0 !important;
    font-size: 25px;
    font-weight: 800;
    margin-top: 25px;
}

/* Developer role */
.footer-role {
    color: #FFFFFF !important;
    font-size: 15px;
    margin-top: 9px;
}

/* Technology badges */
.footer-tech {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.45);
    color: #FFFFFF !important;
    padding: 11px 19px;
    margin: 7px 5px;
    border-radius: 30px;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.3px;
    transition: all 0.3s ease;
}

.footer-tech:hover {
    background: rgba(255,255,255,0.28);
    transform: translateY(-3px);
}

/* Divider */
.footer-line {
    border-top: 1px solid rgba(255,255,255,0.35);
    margin: 30px 0 22px;
}

/* Copyright */
.footer-bottom {
    color: #FFFFFF !important;
    font-size: 13px;
    line-height: 2;
    letter-spacing: 0.3px;
}

/* All footer text */
.premium-footer * {
    box-sizing: border-box;
}

</style>

<div class="premium-footer">

    <div class="footer-title">
        ❤️ Heart Disease Prediction System
    </div>

    <div class="footer-description">
        An Intelligent Machine Learning-Based Healthcare
        Prediction Platform
        <br>
        Turning Health Data into Meaningful Insights
    </div>

    <div class="footer-name">
        👨‍💻 Tejas Vitthal Dubal
    </div>

    <div class="footer-role">
        AI & Machine Learning | Data Science | Data Analytics
    </div>

    <div style="margin-top:28px;">

        <span class="footer-tech">🐍 Python</span>

        <span class="footer-tech">🤖 Scikit-learn</span>

        <span class="footer-tech">📊 Pandas & NumPy</span>

        <span class="footer-tech">⚡ Streamlit</span>

        <span class="footer-tech">🧠 KNN Algorithm</span>

    </div>

    <div class="footer-line"></div>

    <div class="footer-bottom">
        © 2026 Heart Disease Prediction System
        <br>
        Designed & Developed with ❤️ by Tejas Vitthal Dubal
        <br>
        Built using Python | Machine Learning | Streamlit
    </div>

</div>
""")
