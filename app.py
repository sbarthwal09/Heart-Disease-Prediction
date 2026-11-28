import streamlit as st
import pandas as pd
import numpy as np
import pickle
import base64

st.title("Heart Disease Predictor")
tab1,tab2,tab3 = st.tabs(['Predict', 'Bulk Predict', 'Model Information'])

with tab1:
    age = st.number_input("Age (years)", min_value=0, max_value=150)
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic" ])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300)
    cholesterol = st.number_input("Serum Cholesterol (mm/dl)", min_value=0)
    fasting_bs = st.selectbox("Fasting Blood Sugar", [" <= 120 mg/dl", "> 120 mg/dl"])
    resting_ecg = st.selectbox("Resting ECG Results", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
    max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=202)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0)
    st_slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])



    # Convert categorical inputs to numeric
    sex = 0 if sex == "Male" else 1
    chest_pain = ["Atypical Angina", "Non-Anginal Pain", "Asymptomatic", "Typical Angina"].index(chest_pain)
    fasting_bs = 1 if fasting_bs == "> 120 mg/dl" else 0
    resting_ecg = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)
    exercise_angina = 1 if exercise_angina == "Yes" else 0
    st_slope = ["Upsloping", "Flat", "Downsloping"].index(st_slope)



    # Create a DataFrame with user inputs
    input_data = pd.DataFrame({
        'Age': [age],
        'Sex': [sex],
        'ChestPainType': [chest_pain],
        'RestingBP': [resting_bp],
        'Cholesterol': [cholesterol],
        'FastingBS': [fasting_bs],
        'RestingECG': [resting_ecg],
        'MaxHR': [max_hr],
        'ExerciseAngina': [exercise_angina],
        'Oldpeak': [oldpeak],
        'ST_Slope': [st_slope]
        })

    algonames = ['Decision Trees', 'Logistic Regression', 'Random Forest', 'Support Vector Machine']
    modelnames = ['tree.pkl', 'LogisticRegression.pkl', 'RandomForestClassifier.pkl', 'SVM.pkl']

    predictions = []
    def predict_heart_disease(data):
        for modelname in modelnames:
            model = pickle.load(open(modelname,'rb'))
            prediction = model.predict(data)
            predictions.append(prediction)
        return predictions

    # Create a submit button to make predictions
    if st.button("Submit"):
        st.subheader('Results .... ')
        st.markdown('----------------------------')

        result = predict_heart_disease(input_data)

        for i in range(len(predictions)):
            st.subheader(algonames[i])
            if result[i][0] == 0:
                st.write("No heart disease detected.")
            else:
                st.write("Heart disease detected.")
            st.markdown('------------------------')


with tab2:
    st.title("Upload CSV File")
    st.subheader('Instructions to note before uploading the file:')

    st.info("""
    1. No NaN values allowed.
    2. Total 11 features in this order ('Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope').\n
    3. Check the spellings of the feature names.
    4. Feature values conventions: \n
        - Age: age of the patient [years] \n
        - Sex: sex of the patient [0: Male, 1: Female] \n
        - ChestPainType: chest pain type [3: Typical Angina, 0: Atypical Angina, 1: Non-Anginal Pain, 2: Asyntomatic] \n
        - RestingBP: resting blood pressure [mm Hg] \n
        - Cholesterol: serum cholesterol [mm/dl] \n
        - FastingBS: fasting blood sugar [1: if FastingBS > 120 mg/dl, @: otherwise] \n
        - RestingECG: resting electrocardiogram results [0: Normal, 1: having ST-T wave abnormality (T wav inversions and/or ST elevation or ] \n
        - MaxHR: maximum heart rate achieved [Numeric value between 60 and 202] \n
        - ExerciseAngina: exercise-induced angina [1: Yes, @: No] \n
        - Oldpeak: oldpeak = ST [Numeric value measured in depression] \n
        - ST_Slope: the slope of the peak exercise ST segment [0: upsloping, 1: flat, 2: downsloping] \n
""")

    # Create a file uploader in the sidebar
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    # Ensure that the input DataFrame matches the expected columns and format
    expected_columns = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope']

    if uploaded_file is not None:
        input_data = pd.read_csv(uploaded_file)
        model = pickle.load(open('LogisticRegression.pkl', 'rb'))

        if set(expected_columns).issubset(input_data.columns):
            input_data['Prediction LR'] = ''

            for i in range(len(input_data)):
                input_data.loc[i, 'Prediction LR'] = model.predict(
                    input_data.loc[[i], expected_columns]
                )[0]

            input_data.to_csv('PredictedHeartLR.csv', index=False)

            st.subheader("Predictions:")
            st.write(input_data)

            csv_data = input_data.to_csv(index=False).encode('utf-8')
            st.download_button(
                "Download Predictions",
                data=csv_data,
                file_name='PredictedHeartLR.csv',
                mime='text/csv',
            )
        else:
            st.warning("Please make sure the uploaded CSV file has the correct columns.")
    else:
        st.info("Upload a CSV file to get predictions.")

with tab3:
    import plotly.express as px
    data = {'Decisipn Trees': 80.97, 'Logistic Regression': 86.41, 'Random Forest': 83.15, 'Support Vector Machine':84.22}
    Models = list(data.keys())
    Accuracies = list(data.values())
    df = pd.DataFrame(list(zip(Models,Accuracies)),columns=['Models','Accuracies'])
    fig = px.bar(df,y='Accuracies',x='Models')
    st.plotly_chart(fig)
