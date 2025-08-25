**Customer Churn Prediction for a Telecom Company**


**Project Overview**

This project focuses on building a machine learning model to predict customer churn for a telecom company. 
Customer churn, or attrition, is a critical business problem as acquiring new customers is often more expensive than retaining existing ones.
By accurately identifying customers who are at risk of churning, the company can implement targeted retention strategies to improve customer loyalty and profitability.

**Repository Structure**

This repository contains a main Jupyter Notebook for the workflow and a folder for a production-ready web application.

Customer_Churn_Prediction_Final.ipynb: A comprehensive Jupyter Notebook that documents the entire machine learning process, from data cleaning and exploratory data analysis (EDA) to feature engineering, model training, and final evaluation.

Churn Prediction App/: A directory containing the Flask application files for deploying the churn prediction model.

app.py: The main Flask application script that handles web requests, processes user input, and serves model predictions.

preprocessor.py: A script that defines the data preprocessing function used to prepare new user input for the model.

templates/index.html: The HTML template for the web form, allowing users to input customer data for prediction.

best_xgb_with_derived_features.pkl: The final, optimized XGBoost model saved in a pickled format.

scaler.pkl: The fitted StandardScaler object used to normalize numerical features, saved for use in the app.

preprocessor_data.pkl: A Python dictionary containing the names of categorical and numerical columns, as well as the final list of encoded columns used during model training.

training_columns.pkl: A pickled list of the final column order, ensuring that new data is aligned correctly with the model's training data.

**Methodology**

The project followed a standard machine learning pipeline:

**Data Loading and Cleaning:** The raw dataset was loaded, and the TotalCharges column was converted to a float data type to handle non-numeric values. Any missing values were imputed using a combination of tenure and MonthlyCharges.

**Exploratory Data Analysis (EDA):** EDA revealed key insights into customer churn:

**Contract Type:** Customers with month-to-month contracts had a significantly higher churn rate (~43%) compared to those with one-year (~11%) or two-year (~3%) contracts.

**Internet Service:** The churn rate was notably higher for customers with Fiber Optic service (~42%), which may indicate dissatisfaction with the service or its cost.

**Correlation:** Customer tenure had a strong negative correlation with churn, while MonthlyCharges had a positive correlation.


**Feature Engineering:** 

Several new features were created to enhance the model's predictive power:

AvgMonthlyCharges: Calculated as TotalCharges divided by tenure.

ServiceCount: A summary feature representing the total number of services a customer has.

TenureBin: A categorical feature that categorizes tenure into 'Short', 'Medium', and 'Long' bins.

Contract_Internet: An interaction feature combining a customer's contract type and internet service.



**Model Training:** 

The data was split into an 80/20 training and testing set. Due to class imbalance, the training data was oversampled using SMOTE to ensure a 50/50 distribution of churn and non-churn classes.
Three models were trained and evaluated: Logistic Regression, Random Forest, and XGBoost.


**Model and Results**

After training, the models were tuned using Grid Search with cross-validation to optimize for the F1-score of the churn class, as it provides a good balance between precision and recall.
| Model | Accuracy | Precision (Churn) | Recall (Churn) | F1-Score (Churn) | ROC-AUC |
|:---|:---|:---|:---|:---|:---|
| Logistic Regression | 0.735 | 0.500 | 0.698 | 0.583 | 0.816 |
| Random Forest | 0.762 | 0.544 | 0.639 | 0.588 | 0.818 |
| XGBoost | 0.752 | 0.526 | 0.687 | 0.596 | 0.816 |


Based on these results, the XGBoost model was selected as the final model due to its high F1-score for the churn class, which is a key metric for this type of problem.
It effectively balances the need to correctly identify at-risk customers (recall) while minimizing false alarms (precision).

**Feature Importance**

The feature importance analysis from the final XGBoost model highlighted the most critical factors for churn prediction:

**Contract_Internet_Month-to-month_Fiber optic:** This derived feature was the single most important predictor of churn, confirming the EDA finding that this specific combination is highly predictive of a customer leaving.

**Contract_Two year: **The presence of a two-year contract was a strong indicator of customer retention.

**InternetService_No:** Customers without internet service were less likely to churn.

**PaymentMethod_Electronic check:** This payment method was a significant predictor of churn, suggesting potential dissatisfaction or a need for better support for these customers.

**tenure:** Customer tenure continued to be a crucial factor, with longer-tenured customers being more loyal.


**Deployment**

A simple Flask application is provided to demonstrate how the model can be used to predict churn for new customer data.
 

**Business Implications**

The model's insights can be used to inform business decisions and improve customer retention:

**Targeted Incentives:** The company can offer incentives to customers with month-to-month or fiber optic contracts to encourage them to sign a longer-term contract.

**Service Improvements:** Investigate the root causes of dissatisfaction among fiber optic and electronic check users to address service or billing issues.

**Proactive Engagement:** Prioritize customer outreach to those with a high predicted churn probability, offering personalized support or loyalty rewards to prevent them from leaving.
