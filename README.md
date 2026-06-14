# Customer Churn Prediction Using Machine Learning

## Project Overview
Customer churn refers to customers leaving a service or company. This project predicts whether a telecom customer is likely to churn based on customer demographics, account information, subscribed services, and billing details.
The goal is to help businesses identify high-risk customers and take proactive retention actions.

---

## Dataset
Dataset: Telco Customer Churn Dataset

Features include:
* Gender
* Senior Citizen Status
* Partner & Dependents
* Tenure
* Internet Service
* Contract Type
* Payment Method
* Monthly Charges
* Total Charges
* Churn Status

---

## Project Workflow

1. Data Cleaning
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing
4. Feature Encoding
5. Train-Test Split
6. Feature Scaling
7. Logistic Regression Model
8. Random Forest Model
9. Model Evaluation
10. Churn Probability Prediction
11. Excel Report Generation
12. Feature Importance Analysis

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* OpenPyXL

---

## Models Implemented

### Logistic Regression
Used as the baseline classification model.

### Random Forest Classifier
Used to compare performance and identify important features influencing churn.

---

## Results

### Logistic Regression Accuracy
78.75%

### Random Forest Accuracy
78.46%

### Top Churn Factors

* TotalCharges
* MonthlyCharges
* Tenure
* InternetService_Fiber optic
* PaymentMethod_Electronic check

---

## Outputs Generated

### Customer Churn Report
Contains:
* Customer Details
* Predicted Churn Status
* Churn Probability Score

### Feature Importance Report
Ranks features based on their influence on customer churn.

---

## Business Impact
This project helps businesses:

* Identify customers likely to leave
* Prioritize retention campaigns
* Understand major churn drivers
* Improve customer retention strategies
