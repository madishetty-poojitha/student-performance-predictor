import io
import zipfile

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "health", "absences",
    "G1", "G2",
    "schoolsup", "famsup", "paid", "activities", "higher", "internet",
]
YES_NO = ["schoolsup", "famsup", "paid", "activities", "higher", "internet"]


@st.cache_resource
def train_model():
    url = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    outer_zip = zipfile.ZipFile(io.BytesIO(response.content))
    inner_zip = zipfile.ZipFile(io.BytesIO(outer_zip.read("student.zip")))
    df = pd.read_csv(io.BytesIO(inner_zip.read("student-mat.csv")), sep=";")

    X = df[FEATURES].copy()
    for col in YES_NO:
        X[col] = X[col].map({"yes": 1, "no": 0})
    y = df["G3"]

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X, y)
    return model


st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Predictor")
st.write(
    "Predict a student's final grade (G3, out of 20) using the "
    "UCI Student Performance dataset and a Random Forest model."
)
st.caption("Test performance in the notebook: MAE 1.05, RMSE 1.72, R² 0.855.")

model = train_model()

st.subheader("Student details")
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 15, 22, 17)
    medu = st.slider("Mother's education (0-4)", 0, 4, 2)
    fedu = st.slider("Father's education (0-4)", 0, 4, 2)
    traveltime = st.slider("Travel time to school (1-4)", 1, 4, 1)
    studytime = st.slider("Weekly study time level (1-4)", 1, 4, 2)
    failures = st.slider("Past class failures", 0, 3, 0)
    famrel = st.slider("Family relationship quality (1-5)", 1, 5, 4)
    freetime = st.slider("Free time after school (1-5)", 1, 5, 3)
    goout = st.slider("Going out with friends (1-5)", 1, 5, 3)

with col2:
    health = st.slider("Health status (1-5)", 1, 5, 3)
    absences = st.slider("Number of absences", 0, 75, 4)
    g1 = st.slider("First period grade G1 (0-20)", 0, 20, 11)
    g2 = st.slider("Second period grade G2 (0-20)", 0, 20, 11)
    schoolsup = st.selectbox("Extra school support?", ["no", "yes"])
    famsup = st.selectbox("Family educational support?", ["yes", "no"])
    paid = st.selectbox("Paid extra classes?", ["no", "yes"])
    activities = st.selectbox("Extra-curricular activities?", ["no", "yes"])
    higher = st.selectbox("Wants higher education?", ["yes", "no"])
    internet = st.selectbox("Internet access at home?", ["yes", "no"])


def yes_no(value):
    return 1 if value == "yes" else 0


if st.button("Predict final grade"):
    student = pd.DataFrame([{
        "age": age,
        "Medu": medu,
        "Fedu": fedu,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "health": health,
        "absences": absences,
        "G1": g1,
        "G2": g2,
        "schoolsup": yes_no(schoolsup),
        "famsup": yes_no(famsup),
        "paid": yes_no(paid),
        "activities": yes_no(activities),
        "higher": yes_no(higher),
        "internet": yes_no(internet),
    }])[FEATURES]

    prediction = float(np.clip(model.predict(student), 0, 20)[0])
    st.success(f"Predicted final grade (G3): {prediction:.2f} / 20")

    if prediction < 10:
        st.warning("This student may need extra support.")
    elif prediction < 14:
        st.info("This student is in the average range. Consistent study can help.")
    else:
        st.balloons()
        st.info("This student is predicted to perform well.")

st.caption(
    "Note: This is a learning project on a small dataset of 395 students. "
    "Earlier grades, especially G2, strongly influence the prediction."
)
