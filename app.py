


#importing libraries
import streamlit as st
import pandas as pd
import numpy as np
import pickle

#loading .pkl files
with open("xgb_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoders.pkl", "rb") as f:
    label_encoders = pickle.load(f)

with open("target_encoders.pkl", "rb") as f:
    target_encoders = pickle.load(f)

with open("model_column.pkl", "rb") as f:
    model_columns = pickle.load(f)


#App title
st.title("INX EMPLOYEE PERFORMANCE PREDICTION APP")
st.write("This App Predicts Employee's Performance Given Various Factors")

st .subheader("Enter Employee's Details")

#input form
st.markdown("### Demographics")
age = st.number_input("Age",min_value=18,max_value=65,step=1)
gender = st.selectbox("Gender",["Male","Female"])
education_background = st.selectbox("Education Background",["Technical Degree","Marketing","Life Sciences","Medical","Human Resources","Other"])
marital_status = st.selectbox("Marital Status",["Single","Married","Divorced"])

st.markdown("### job Information")
department = st.selectbox("Department",["Development","Sales","Research & Development","Human Resources","Finance","Data Science"])
job_role = st.selectbox("EmpJobRole",["Business Analyst","Senior Developer","Sales Representative","Delivery Manager","Finance Manager","Technical Architect",
"Manager","Healthcare Representative","Laboratory Technician","Sales Executive","Developer","Technical Lead","Senior Manager R&D","Manufacturing Director",
"Manager R&D","Data Scientist","Human Resources","Research Director","Research Scientist"])
business_travel = st.selectbox("Business Travel Frequency",["Non-Travel","Travel_Rarely","Travel_Frequently"])
distance_km = st.number_input("Distance From Home",min_value=1,max_value=150)

st.markdown("Satisfaction Ratings")
education_level = st.selectbox("Education Level",["1","2","3","4"])
environment_satisfaction = st.selectbox("Environment Satisfaction",["1","2","3","4"])
job_involvement =st.selectbox ("Job Involvement",["1","2","3","4"])
job_satisfaction = st.selectbox("Job Satisfaction",["1","2","3","4"])
relationship_satisfaction = st.selectbox("Relationship Satisfaction",["1","2","3","4"])
worklife_balance = st.selectbox("Work Life Balance",["1","2","3","4"])

st.markdown("Experience and Performance History")
job_level = st.selectbox("Job Level",["1","2","3","4","5"])
salary_hike = st.number_input("Last Salary Hike %",min_value=0,max_value=30)
work_experience = st.number_input("Total Work Experience(Yrs)",min_value=0,max_value=40)
years_company = st.number_input("Years At Company",min_value=0,max_value=40)
years_role = st.number_input("Years In Current Role",min_value=0,max_value=40)
years_promo = st.number_input("Years Since Last Promotion",min_value=0,max_value=40)
years_manager = st.number_input("Years With Current Manger",min_value=0,max_value=40)
num_companies = st.number_input("Number of Companies Worked",min_value=0,max_value=20)
training = st.number_input("Training Times Last Year",min_value=0,max_value=20)
overtime = st.selectbox("Overtime",["No","Yes"])
attrition = st.selectbox("Attrition",["No","Yes"])
hourly_rate = st.number_input("Hourly Rate",min_value=0,max_value=150)


#feature rows
input_data = {  
    "Age": age,
    "Gender": gender,
    "EducationBackground": education_background,
    "MaritalStatus": marital_status,
    "EmpDepartment": department,
    "EmpJobRole": job_role,
    "BusinessTravelFrequency": business_travel,
    "DistanceFromHome": distance_km,
    "EmpEducationLevel": education_level,
    "EmpEnvironmentSatisfaction": environment_satisfaction,
    "EmpHourlyRate": hourly_rate,
    "EmpJobInvolvement": job_involvement,
    "EmpJobLevel": job_level,
    "EmpJobSatisfaction": job_satisfaction,
    "NumCompaniesWorked": num_companies,
    "OverTime": overtime,
    "EmpLastSalaryHikePercent": salary_hike,
    "EmpRelationshipSatisfaction": relationship_satisfaction,
    "TotalWorkExperienceInYears": work_experience,
    "TrainingTimesLastYear": training,
    "EmpWorkLifeBalance": worklife_balance,
    "ExperienceYearsAtThisCompany": years_company,
    "ExperienceYearsInCurrentRole": years_role,
    "YearsSinceLastPromotion": years_promo,
    "YearsWithCurrManager": years_manager,
    "Attrition": attrition,
 }
df_input = pd.DataFrame(input_data, index=[0])

# Safe transform function
def safe_transform(le, value):
    value = str(value)  # convert to string
    if value in le.classes_:
        return le.transform([value])[0]
    else:
        return -1  # unseen label → fallback value  

# Applying encoders 
for col in df_input.columns:
    if col in label_encoders:
        df_input[col] = df_input[col].astype(str).apply(lambda x: safe_transform(label_encoders[col], x))



# Align columns
df_input = df_input.reindex(columns=model_columns, fill_value=0)

df_input = df_input.astype(float)

mapping = {
    0: "Low",
    1: "Good",
    2: "Excellent",
}

# Prediction
if st.button("Predict Performance Rating"):
    prediction = model.predict(df_input)[0]
    st.subheader("Prediction Result")
    st.write(f"Employee performance Rating: {mapping[prediction]}")











































