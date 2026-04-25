import streamlit as st
import numpy as np
import joblib

model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Iris Prediction using SVM")

sepal_length = st.number_input("Sepal Length")
sepal_width = st.number_input("Sepal Width")
petal_length = st.number_input("Petal Length")
petal_width = st.number_input("Petal Width")

if st.button("Predict"):

    data = np.array([[sepal_length, sepal_width,
                      petal_length, petal_width]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    st.success(f"Prediction: {prediction[0]}")