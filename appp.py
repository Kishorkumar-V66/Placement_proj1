
import streamlit as st
import pickle
import numpy as np

st.title("PLACEMENT PROJECT TEST")

# Load Model and Scaler
with open("placement_model.pkl", "rb") as file:
    model, scaler = pickle.load(file)

# Title
st.title("🎓 Student Placement Prediction Using KNN")

st.write("### Enter Student Details")

# User Inputs
cgpa = st.number_input(
    "CGPA",
    min_value=0.0,
    max_value=10.0,
    value=7.5,
    step=0.1
)

aptitude = st.number_input(
    "Aptitude Score",
    min_value=0,
    max_value=100,
    value=70
)

communication = st.number_input(
    "Communication Skills (1-10)",
    min_value=1,
    max_value=10,
    value=7
)

projects = st.number_input(
    "Projects Completed",
    min_value=0,
    max_value=10,
    value=2
)

# Prediction
if st.button("Predict"):

    input_data = np.array([[cgpa, aptitude, communication, projects]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.success("🎉 Prediction: Student is Likely to be Placed")
    else:
        st.error("❌ Prediction: Student is Not Likely to be Placed")