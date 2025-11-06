import joblib
import pandas as pd
import numpy as np

# Load the trained model
model = joblib.load('models/model.pkl')

# Load the data (for example, using a new patient data for prediction)
def make_prediction(input_data):
    # Input data should be in the same format as the training data
    prediction = model.predict(input_data)
    return prediction

# Example of loading new data (a single patient record as a DataFrame)
new_patient_data = pd.DataFrame({
    'age': [58],
    'sex': [1],
    'cp': [3],
    'trestbps': [140],
    'chol': [233],
    'fbs': [0],
    'restecg': [0],
    'thalach': [150],
    'exang': [0],
    'oldpeak': [1.0],
    'slope': [2],
    'ca': [0],
    'thal': [2]
})

# Make the prediction
prediction = make_prediction(new_patient_data)
print("Predicted target:", prediction)
