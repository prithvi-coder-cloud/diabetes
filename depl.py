import pandas as pd
import numpy as np
import streamlit as st
import pickle

# load the saved model
MODEL_PATH = 'diabetes.sav'

try:
    with open(MODEL_PATH, 'rb') as f:
        loaded_model = pickle.load(f)
except Exception as e:
    st.error(f"Failed to load model: {e}")
    loaded_model = None


def diabetes_prediction(input_data):

    if loaded_model is None:
        return "Model not loaded"

    input_data_as_numpy_array = np.asarray(input_data, dtype=float)

    input_data_reshape = input_data_as_numpy_array.reshape(1, -1)

    prediction = loaded_model.predict(input_data_reshape)

    if prediction[0] == 0:
        return 'The person is NOT diabetic'
    else:
        return 'The person IS diabetic'


def main():

    st.title("Diabetes Prediction Web App")

    st.write("Enter patient health details below:")

    Pregnancies = st.number_input('Number of Pregnancies', min_value=0, value=0)

    Glucose = st.number_input('Glucose Level', min_value=0.0, value=120.0)

    BloodPressure = st.number_input('Blood Pressure value', min_value=0.0, value=70.0)

    SkinThickness = st.number_input('Skin Thickness value', min_value=0.0, value=20.0)

    Insulin = st.number_input('Insulin Level', min_value=0.0, value=80.0)

    BMI = st.number_input('BMI value', min_value=0.0, value=25.0)

    DiabetesPedigreeFunction = st.number_input('Diabetes Pedigree Function', min_value=0.0, value=0.5)

    Age = st.number_input('Age of the person', min_value=1, max_value=120, value=30)


    input_features = [
        Pregnancies,
        Glucose,
        BloodPressure,
        SkinThickness,
        Insulin,
        BMI,
        DiabetesPedigreeFunction,
        Age
    ]


    if st.button('Predict Diabetes'):
        result = diabetes_prediction(input_features)
        st.success(result)


if __name__ == '__main__':
    main()