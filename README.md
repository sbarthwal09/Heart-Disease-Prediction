# Heart Disease Prediction

A small end-to-end machine learning demo that predicts the presence of heart disease from clinical features. The project contains a training notebook (`model.ipynb`) and a Streamlit web app (`app.py`) that serves four trained classifiers.

> **Disclaimer:** This is an educational demo, not a medical device. Predictions must not be used for diagnosis or clinical decisions.

## Features

- Exploratory data analysis, categorical encoding, and KNN imputation in `model.ipynb`
- Training and evaluation of four classifiers:
  - Logistic Regression
  - Support Vector Machine
  - Decision Tree
  - Random Forest
- Serialized model artifacts as `.pkl` files
- Streamlit app with:
  - **Predict** — single-patient prediction from all four models
  - **Bulk Predict** — CSV upload with Logistic Regression predictions and downloadable output
  - **Model Information** — hardcoded accuracy/F1 comparison chart

## Project structure

```text
.
├── app.py                          # Streamlit application
├── model.ipynb                     # Training, evaluation, and model export notebook
├── heart.csv                       # Dataset (918 rows, 12 columns)
├── LogisticRegression.pkl          # Exported Logistic Regression model
├── SVM.pkl                         # Exported SVM model
├── tree.pkl                        # Exported Decision Tree model
├── RandomForestClassifier.pkl      # Exported Random Forest model
└── README.md
```

## Dataset

The dataset is the Kaggle-style `heart-failure-prediction` dataset (`fedesoriano/heart-failure-prediction`) stored locally as `heart.csv`.

- 918 rows, 12 columns
- Target: `HeartDisease` (`0` = no disease, `1` = disease)
- 11 input features

The notebook downloads the Kaggle dataset but reads `heart.csv` from the working directory. Keep them in sync if the dataset changes.


## Input schema

For **Bulk Predict**, upload a CSV containing these 11 columns in any order, with no missing values:

| Column | Type / encoding |
| --- | --- |
| `Age` | Numeric age in years |
| `Sex` | `0` = Male, `1` = Female |
| `ChestPainType` | `0` = Atypical Angina, `1` = Non-Anginal Pain, `2` = Asymptomatic, `3` = Typical Angina |
| `RestingBP` | Resting blood pressure in mm Hg |
| `Cholesterol` | Serum cholesterol in mm/dl |
| `FastingBS` | `0` = <= 120 mg/dl, `1` = > 120 mg/dl |
| `RestingECG` | `0` = Normal, `1` = ST-T abnormality, `2` = Left Ventricular Hypertrophy |
| `MaxHR` | Maximum heart rate achieved, 60–202 |
| `ExerciseAngina` | `0` = No, `1` = Yes |
| `Oldpeak` | ST depression; negative values are valid |
| `ST_Slope` | `0` = Up, `1` = Flat, `2` = Down |

Do not include the `HeartDisease` target column in uploaded files.
