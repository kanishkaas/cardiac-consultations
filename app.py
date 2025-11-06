import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import warnings
import joblib

from PIL import Image


image = Image.open("background.jpg")

st.set_page_config(page_title="Heart Disease Prediction",
                   page_icon="💉", layout='centered', initial_sidebar_state='auto')  
st.image(image)
# Data columns
feature_names_best = ['age', 'sex', 'cp', 'trestbps', 'chol',
                      'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

gender_dict = {"Male": 1, "Female": 0}
chest_pain_dict = {"Typical Angina": 0, "Atypical Angina": 1,
                   "Non-Anginal pain": 2, "Asymptomatic": 3	}
ecg_dict = {"Normal": 0, "Wave Abnormality": 1,
            "Left Ventricular Hypertrophy": 2}
slope_dict = {"Unsloping": 0, "Flat": 1,
              "Downsloping": 2}
thal_dict = {"Normal": 0, "Fixed Defect": 1,
             "Reversible Defect": 2}
fluoroscopy = {"Fluoroscopy-0": 0, "Fluoroscopy-1":1, "Fluoroscopy-2": 2, "Fluoroscopy-3": 3}
feature_dict = {"Yes": 1, "No": 0}


def load_image(img):
    im = Image.open(os.path.join(img))
    return im



def load_model(modelfile):
    loaded_model = joblib.load(modelfile)
    return loaded_model



def get_value(val, my_dict):
    for key, value in my_dict.items():
        if val == key:
            return value


# title
html_temp = """
<div>
<h1 style="color:crimson;text-align:left;">Early Diagnosis of Heart Failure Prediction</h1>
</div>
"""
st.markdown(html_temp, unsafe_allow_html=True)

if st.checkbox("Information"):
    '''
    Heart failure (HF) remains one of the leading and most challenging health conditions globally, affecting millions of individuals each year. It occurs when the heart is unable to pump enough blood to meet the body’s needs, often resulting in symptoms such as fatigue, shortness of breath, and swollen extremities.

Despite medical advances, HF continues to significantly impact quality of life and remains a major contributor to hospitalizations and mortality, especially in high-income countries. The situation is even more critical in low- and middle-income regions, where access to diagnostic facilities and specialized healthcare professionals is often limited, particularly in rural areas.

Given these challenges, early and accurate prediction of heart failure risk is crucial. Leveraging AI-driven predictive models can help identify at-risk individuals before severe symptoms develop, enabling timely intervention and more effective disease management. This not only improves patient outcomes but also reduces healthcare burdens and enhances overall well-being and productivity.
    '''

# Logo
st.sidebar.image('real-heart-icon-png-.png', width=120)
st.sidebar.title("Vitals Form")

# Age of the patient
age = st.sidebar.number_input("Age (Year)", 1, 100)

# Male or Female
sex = st.sidebar.radio("Sex", tuple(gender_dict.keys()))

# Chest Pain Type
cpt = st.sidebar.radio("Chest Pain Type", tuple(chest_pain_dict.keys()))

# resting blood pressure
rbp = st.sidebar.number_input("Resting Blood Pressure (mmHg)", 1, 7861)

# serum cholesterol
sch = st.sidebar.number_input(
    "Serum Cholesterol (mg/dL)", 1, 7861)

# fasting blood sugar > 120 mg/dL (likely to be diabetic) 1 = true; 0 = false
fbs_num = st.sidebar.number_input("Fasting Blood Sugar (mg/dl)", 1, 500)
if fbs_num > 120:
    fbs = True
else:
    fbs = False

# resting electrocardiogram results
res = st.sidebar.radio(
    "Resting Electrocardiographic Results", tuple(ecg_dict.keys()))

# maximum heart rate achieved
mhr = st.sidebar.number_input("Maximum Heart Rate Achieved", 0.0, 100000.0)

# exercise induced angina
eia = st.sidebar.radio("Exercise Induced Angina", tuple(feature_dict.keys()))

# ST depression induced by exercise relative to rest
opk = st.sidebar.number_input("Old Peak (mm)", 1, 1000)

#  the slope of the peak exercise ST segment
pes = st.sidebar.radio("Peak Exercise Slope", tuple(slope_dict.keys()))

# number of major vessels (0-3) colored by fluoroscopy
vca = st.sidebar.radio(
    "Number of Major Vessels Colored by fluoroscopy", tuple(fluoroscopy.keys()))

# Thallium testing
tha = st.sidebar.radio("Thallium Scan", tuple(thal_dict.keys()))


feature_list = [age, get_value(sex, gender_dict), get_value(cpt, chest_pain_dict), rbp, sch,
                int(fbs), get_value(res, ecg_dict), mhr, get_value(eia, feature_dict), opk, get_value(pes, slope_dict), get_value(vca, fluoroscopy), get_value(tha, thal_dict)]

pretty_result = {"Age": age, "Sex": sex, "Chest Pain Type": cpt, "Resting Blood Pressure (mmHg)": rbp, "Serum Cholesterol (mg/dL)": sch, "Fasting Blood Sugar (mg/dl)": fbs, "Resting Electrocardiographic Results": res,
                 "Maximum Heart Rate Achieved": mhr, "Exercise Induced Angina": eia, "Old Peak (mm)": opk, "Peak Exercise Slope": pes, "Number of Major Vessels Colored by fluoroscopy": vca, "Thallium Scan": tha}
'''
## These are the values you entered 🧑‍⚕
'''
st.json(pretty_result)
single_sample = np.array(feature_list).reshape(1, -1)

if st.button("Predict"):
    '''
    ## Results 👁‍🗨

    '''
    loaded_model = load_model('models/model.pkl')
    prediction = loaded_model.predict(single_sample)
    pred_prob = loaded_model.predict_proba(single_sample)

    if prediction == 1:
        st.error("The person will have a disease!")
    else:
        st.success("The person is healthy!")

    proba_healthy, proba_disease = pred_prob[0]
    health_str = f"{proba_healthy*100:.2f}%"
    disease_str = f"{proba_disease*100:.2f}%"

    st.table(pd.DataFrame({'Health': [health_str],
                           'Disease': [disease_str]}, index=['Probability']))



st.sidebar.subheader("Source code")
st.sidebar.info('''

[![Github](https://i.ibb.co/vDLv9z9/iconfinder-mark-github-298822-3.png)](https://github.com/kanishkaas)
**Github**
''')

hide_menu_style = """
        <style>
        #MainMenu {visibility: hidden;}
        </style>
        """
st.markdown(hide_menu_style, unsafe_allow_html=True)
