Project Overview

This project uses HR data from INX Future Inc. to explore patterns in employee performance and build a predictive model that classifies employees into:

Low

Good

Excellent

The solution includes:

Exploratory Data Analysis (EDA)

Feature engineering & preprocessing

Model training (Logistic Regression, Decision Tree, Random Forest, XGBoost)

Hyperparameter tuning

SHAP explainability

Deployment through a Streamlit web app

Business insights & recommendations

Objectives

- Identify department-wise performance trends
- Understand the top factors influencing employee performance
- Build a predictive model to assist HR in hiring and evaluations
- Provide actionable recommendations for workforce improvement
EDA Highlights

Key insights identified during Exploratory Data Analysis:

Higher Job Level and Total Work Experience correlate strongly with better performance.

Employee Job Satisfaction and Environment Satisfaction significantly impact results.

Sales & HR departments show higher performance variation than R&D.

Longer periods without promotion negatively affect performance.

Modeling Approach

Four machine learning algorithms were trained and evaluated:

Model	            Accuracy	Notes
Logistic Regression	Moderate	Baseline linear model
Decision Tree	    Good	    Captures non-linear patterns
Random Forest	    Strong	    Handles feature interactions well
XGBoost	Best        (~93%)	    Highest accuracy, robust
Best Model

XGBoost Classifier
Saved as: xgb_model.pkl

Hyperparameter tuning using RandomizedSearchCV further improved stability and class balance.

Explainability (SHAP Analysis)

To ensure transparency, SHAP was used to explain model behavior.

Top performance drivers:

Job Level

Total Work Experience

Job Satisfaction

Environment Satisfaction

Years Since Last Promotion

SHAP visualizations help HR understand why the model makes each prediction.

Streamlit App

A simple and interactive web interface is provided through Streamlit:

Accepts employee details as input

Encodes features using stored label encoders

Outputs predicted performance rating

Displays results instantly

Run the app:

streamlit run app.py

Business Recommendations

Based on insights:

Enhance job satisfaction and workplace environment

Improve promotion structures and career pathways

Increase training and leadership development programs

Use the predictive model to support hiring and performance reviews

Technologies Used

Python

Pandas, NumPy

Scikit-Learn

XGBoost

SHAP

Matplotlib, Seaborn

Streamlit

Jupyter Notebook

How to Run the Project

Clone this repository:

git clone <https://github.com/NjorogeNancy/Employee-Analysis>


Install dependencies:

pip install -r requirements.txt


Run the Streamlit app:

streamlit run app.py

References

Scikit-Learn Documentation

XGBoost Documentation

Streamlit Documentation

SHAP Explainability Framework