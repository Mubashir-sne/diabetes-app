import streamlit as st
import pandas as pd
import pickle

# Load the trained model and scaler
with open('logistic_regression_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('scaler.pkl', 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)

# Set the Streamlit application title
st.title('Diabetes Prediction App')

# Create input fields for each feature
st.sidebar.header('Patient Data Input')

pregnancies = st.sidebar.number_input('Pregnancies', min_value=0, max_value=17, value=3)
glucose = st.sidebar.number_input('Glucose', min_value=0, max_value=200, value=120)
blood_pressure = st.sidebar.number_input('BloodPressure', min_value=0, max_value=122, value=70)
skin_thickness = st.sidebar.number_input('SkinThickness', min_value=0, max_value=99, value=20)
insulin = st.sidebar.number_input('Insulin', min_value=0, max_value=846, value=80)
bmi = st.sidebar.number_input('BMI', min_value=0.0, max_value=67.1, value=32.0)
diabetes_pedigree_function = st.sidebar.number_input('DiabetesPedigreeFunction', min_value=0.0, max_value=2.5, value=0.47)
age = st.sidebar.number_input('Age', min_value=21, max_value=81, value=30)

# Prediction button
if st.button('Predict Diabetes'):
    # Organize input values into a DataFrame
    input_data = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree_function, age]],
                              columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])
    
    # Scale the input data
    scaled_input_data = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(scaled_input_data)
    prediction_proba = model.predict_proba(scaled_input_data)[:, 1]
    
    # Display the result
    if prediction[0] == 1:
        st.error(f'Prediction: Diabetic (Probability: {prediction_proba[0]:.2f})')
    else:
        st.success(f'Prediction: Not Diabetic (Probability: {prediction_proba[0]:.2f})')
