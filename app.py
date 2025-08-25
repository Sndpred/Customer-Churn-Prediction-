from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Load the model, scaler, preprocessor data, and training columns
model = joblib.load('best_xgb_with_derived_features.pkl')
scaler = joblib.load('scaler.pkl')
preprocessor_data = joblib.load('preprocessor_data.pkl')
training_columns = joblib.load('training_columns.pkl')

categorical_cols = preprocessor_data['categorical_cols']
numerical_cols = preprocessor_data['numerical_cols']

# Function to preprocess new input data
def preprocess_new_data(input_data):
    # Convert input to DataFrame
    df_new = pd.DataFrame([input_data])

    # Ensure correct data types
    try:
        df_new = df_new.astype({
            'gender': int,
            'SeniorCitizen': int,
            'Partner': int,
            'Dependents': int,
            'tenure': int,
            'PhoneService': int,
            'PaperlessBilling': int,
            'MonthlyCharges': float,
            'TotalCharges': float,
            'MultipleLines': str,
            'InternetService': str,
            'OnlineSecurity': str,
            'OnlineBackup': str,
            'DeviceProtection': str,
            'TechSupport': str,
            'StreamingTV': str,
            'StreamingMovies': str,
            'Contract': str,
            'PaymentMethod': str
        })
    except ValueError as e:
        raise ValueError(f"Invalid input data types: {str(e)}")

    # Derived Features
    df_new['AvgMonthlyCharges'] = np.where(df_new['tenure'] > 0, df_new['TotalCharges'] / df_new['tenure'], df_new['MonthlyCharges'])

    # Map service columns to numeric
    service_cols = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in service_cols:
        df_new[col] = df_new[col].map({'Yes': 1, 'No': 0, 'No phone service': 0, 'No internet service': 0}).fillna(0)

    # InternetService Binary for ServiceCount
    df_new['InternetService_Binary'] = df_new['InternetService'].map({'DSL': 1, 'Fiber optic': 1, 'No': 0}).fillna(0)

    # ServiceCount
    df_new['ServiceCount'] = df_new[['PhoneService'] + service_cols + ['InternetService_Binary']].sum(axis=1)

    # TenureBin
    df_new['TenureBin'] = pd.cut(df_new['tenure'], bins=[-1, 12, 36, 72], labels=['Short', 'Medium', 'Long'])

    # Contract_Internet
    df_new['Contract_Internet'] = df_new['Contract'] + '_' + df_new['InternetService']

    # One-hot encoding
    df_encoded = pd.get_dummies(df_new, columns=categorical_cols, drop_first=True)

    # Drop temporary column
    df_encoded = df_encoded.drop('InternetService_Binary', axis=1, errors='ignore')

    # Align columns with training data
    for col in training_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    df_encoded = df_encoded[training_columns]  # Reorder to match training columns exactly

    # Scale numerical features
    df_encoded[numerical_cols] = scaler.transform(df_encoded[numerical_cols])

    return df_encoded

# Home route (input form and results)
@app.route('/', methods=['GET', 'POST'])
def home():
    error = None
    churn_status = None
    probability = None

    if request.method == 'POST':
        try:
            # Get input data from form
            input_data = {
                'gender': request.form['gender'],
                'SeniorCitizen': request.form['SeniorCitizen'],
                'Partner': request.form['Partner'],
                'Dependents': request.form['Dependents'],
                'tenure': request.form['tenure'],
                'PhoneService': request.form['PhoneService'],
                'MultipleLines': request.form['MultipleLines'],
                'InternetService': request.form['InternetService'],
                'OnlineSecurity': request.form['OnlineSecurity'],
                'OnlineBackup': request.form['OnlineBackup'],
                'DeviceProtection': request.form['DeviceProtection'],
                'TechSupport': request.form['TechSupport'],
                'StreamingTV': request.form['StreamingTV'],
                'StreamingMovies': request.form['StreamingMovies'],
                'Contract': request.form['Contract'],
                'PaperlessBilling': request.form['PaperlessBilling'],
                'PaymentMethod': request.form['PaymentMethod'],
                'MonthlyCharges': request.form['MonthlyCharges'],
                'TotalCharges': request.form['TotalCharges']
            }

            # Preprocess and predict
            X_new = preprocess_new_data(input_data)
            prediction = model.predict(X_new)[0]
            probability = model.predict_proba(X_new)[0][1] * 100
            churn_status = 'Churn (Yes)' if prediction == 1 else 'No Churn (No)'

        except Exception as e:
            error = f"Error: {str(e)}"

    return render_template('index.html', error=error, churn_status=churn_status, probability=probability)

if __name__ == '__main__':
    app.run(debug=True)