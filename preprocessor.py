import joblib
import pandas as pd

# Loading the pre-trained scaler and column names from the notebook.
scaler = joblib.load('scaler.pkl')
preprocessor_data = joblib.load('preprocessor_data.pkl')
encoded_cols = preprocessor_data['encoded_cols']
numerical_cols = preprocessor_data['numerical_cols']

def preprocess_input(input_data):
    """
    Preprocesses raw input data from the web form to be used by the model.
    """
    # Create a DataFrame from the input data
    input_df = pd.DataFrame([input_data])
    
    # One-hot encode categorical features
    # Use reindex to align columns with the training data
    input_encoded = pd.get_dummies(input_df, columns=preprocessor_data['categorical_cols'], drop_first=True)
    input_encoded = input_encoded.reindex(columns=encoded_cols, fill_value=0)

    # Scale numerical features
    input_encoded[numerical_cols] = scaler.transform(input_encoded[numerical_cols])
    
    return input_encoded