"""Streamlit UI for the Student Stress Level classifier (Logistic Regression).

Keep student_stress_model.pkl in the same folder as this file, then run:
    streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "student_stress_model.pkl"

# Same encoding as the training notebook
STUDENT_TYPES = {"School": 0, "College": 1, "Working student": 2}

FEATURES = [
    "Student_Type", "Sleep_Hours", "Study_Hours", "Social_Media_Hours",
    "Attendance", "Exam_Pressure", "Family_Support",
]

# StandardScaler values, rebuilt from the dataset using the notebook's steps
# (drop duplicates, fill missing values, 80/20 stratified split, random_state=42).
# If you retrain the model, these must be updated too.
SCALER_MEAN = [
    0.9550049067713444, 6.458860226727895, 4.685695399721244, 3.555185356510981,
    81.4096679356952, 5.359470068694799, 5.823258096172719,
]
SCALER_SCALE = [
    0.6517787054204175, 1.4630417719216426, 2.189213782182955, 1.8524885172970311,
    11.685767581775023, 2.333278073660662, 2.165722072045975,
]

st.set_page_config(page_title="Student Stress Predictor", page_icon="🎓", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def scale(raw: pd.DataFrame) -> pd.DataFrame:
    return (raw[FEATURES] - SCALER_MEAN) / SCALER_SCALE


st.title("🎓 Student Stress Level Predictor")
st.write("Enter a student's daily habits to estimate whether their stress level is high or low.")

if not MODEL_PATH.exists():
    st.error(f"Model file not found. Put `{MODEL_PATH.name}` in the same folder as `app.py`.")
    st.stop()

model = load_model()

with st.form("student_form"):
    student_type = st.selectbox("Student type", list(STUDENT_TYPES), index=1)

    left, right = st.columns(2)
    with left:
        sleep = st.slider("Sleep hours per day", 2.0, 10.0, 6.5, 0.1)
        study = st.slider("Study hours per day", 0.0, 16.0, 4.5, 0.1)
        social = st.slider("Social media hours per day", 0.0, 10.0, 3.5, 0.1)
    with right:
        attendance = st.slider("Attendance (%)", 0.0, 100.0, 82.0, 0.5)
        pressure = st.slider("Exam pressure (1 = low, 10 = high)", 1, 10, 5)
        support = st.slider("Family support (1 = low, 10 = high)", 1, 10, 6)

    submitted = st.form_submit_button("Predict stress level", type="primary")

if submitted:
    if sleep + study + social > 24:
        st.error("Sleep, study and social media hours add up to more than 24. Please correct them.")
        st.stop()

    raw = pd.DataFrame(
        [[STUDENT_TYPES[student_type], sleep, study, social, attendance, pressure, support]],
        columns=FEATURES,
    )
    scaled = scale(raw)
    prediction = int(model.predict(scaled)[0])
    high_probability = float(model.predict_proba(scaled)[0, 1])

    st.subheader("Result")
    if prediction == 1:
        st.error("**High stress** predicted")
    else:
        st.success("**Low stress** predicted")

    st.metric("Estimated probability of high stress", f"{high_probability:.1%}")
    st.progress(high_probability)

    st.subheader("What influenced this result")
    st.caption(
        "Compared with an average student in the training data. "
        "Positive values push towards high stress, negative values towards low stress."
    )
    effects = pd.DataFrame(
        {"Effect": scaled.iloc[0].to_numpy() * model.coef_[0]},
        index=[name.replace("_", " ") for name in FEATURES],
    )
    st.bar_chart(effects, horizontal=True)

st.divider()
st.caption(
    "Model: Logistic Regression, about 82% accuracy on test data. "
    "This is a learning project, not a medical or psychological assessment."
)
