import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Set page config
st.set_page_config(page_title="Healthcare Outcome Predictor", layout="wide")

# Load Data
@st.cache_data
def load_data():
    return pd.read_csv('data/healthcare_data_cleaned.csv')

@st.cache_resource
def load_model():
    with open('dashboard/models/best_model.pkl', 'rb') as f:
        return pickle.load(f)

df = load_data()
model = load_model()

# Sidebar
st.sidebar.title("Healthcare Analytics")
page = st.sidebar.selectbox("Choose a page", ["Overview", "Patient Prediction", "Cost-Effectiveness", "Model Insights"])

if page == "Overview":
    st.title("Patient Treatment Outcome Overview")
    st.write("This dashboard provides insights into patient treatment outcomes, predictive modeling, and cost-effectiveness analysis.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Outcome Distribution")
        fig, ax = plt.subplots()
        sns.countplot(data=df, x='Outcome', palette='viridis', ax=ax)
        st.pyplot(fig)
    
    with col2:
        st.subheader("Treatment Success Rates")
        success_rates = df.groupby('Treatment_Type')['Outcome'].mean()
        st.bar_chart(success_rates)

    st.subheader("Key Clinical Metrics Correlation")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
    st.pyplot(fig)

elif page == "Patient Prediction":
    st.title("Patient Outcome Prediction")
    st.write("Input patient clinical data to predict the likelihood of a positive treatment outcome.")
    
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.slider("Age", 18, 90, 50)
            gender = st.selectbox("Gender", ["Male", "Female"])
            ethnicity = st.selectbox("Ethnicity", df['Ethnicity'].unique())
        with col2:
            smoking = st.selectbox("Smoking Status", df['Smoking_Status'].unique())
            activity = st.selectbox("Physical Activity", df['Physical_Activity_Level'].unique())
            alcohol = st.selectbox("Alcohol Consumption", df['Alcohol_Consumption'].unique())
        with col3:
            sys_bp = st.number_input("Systolic BP", 90, 200, 130)
            chol = st.number_input("Cholesterol", 100, 400, 200)
            glucose = st.number_input("Glucose", 50, 300, 100)
            
        treatment = st.selectbox("Proposed Treatment", df['Treatment_Type'].unique())
        height = 170 # Default for mock
        weight = 80  # Default for mock
        
        submit = st.form_submit_button("Predict Outcome")
        
    if submit:
        # Prepare input DataFrames (ensure all mandatory features are present)
        input_data = pd.DataFrame({
            'Age': [age],
            'Gender': [gender],
            'Ethnicity': [ethnicity],
            'Smoking_Status': [smoking],
            'Alcohol_Consumption': [alcohol],
            'Physical_Activity_Level': [activity],
            'Height_cm': [height],
            'Weight_kg': [weight],
            'Systolic_BP': [sys_bp],
            'Diastolic_BP': [85], # Mock
            'Cholesterol_mgDL': [chol],
            'Glucose_mgDL': [glucose],
            'Treatment_Type': [treatment],
            'Hospital_Visits_12m': [2] # Mock
        })
        
        # Feature Engineering (Replicate modeling script)
        input_data['BMI'] = input_data['Weight_kg'] / ((input_data['Height_cm'] / 100) ** 2)
        def categorize_bp(row):
            sys = row['Systolic_BP']
            if sys < 120: return 'Normal'
            elif sys < 130: return 'Elevated'
            elif sys < 140: return 'Stage 1'
            else: return 'Stage 2'
        input_data['BP_Category'] = input_data.apply(categorize_bp, axis=1)
        input_data['Risk_Score'] = (
            (input_data['Age'] > 60).astype(int) + 
            (input_data['Smoking_Status'] == 'Current').astype(int) + 
            (input_data['Systolic_BP'] > 140).astype(int) +
            (input_data['BMI'] > 30).astype(int)
        )
        activity_map = {'Low': 0, 'Moderate': 1, 'High': 2}
        smoking_map = {'Never': 2, 'Former': 1, 'Current': 0}
        input_data['Lifestyle_Index'] = input_data['Physical_Activity_Level'].map(activity_map) + input_data['Smoking_Status'].map(smoking_map)
        input_data['Age_Group'] = pd.cut(input_data['Age'], bins=[0, 30, 45, 60, 100], labels=['Young', 'Adult', 'Middle-Aged', 'Senior'])
        
        # Predict
        prob = model.predict_proba(input_data)[0][1]
        prediction = "Positive" if prob > 0.5 else "Negative"
        
        st.subheader(f"Prediction: {prediction}")
        st.write(f"Probability of Positive Outcome: {prob:.2%}")
        st.progress(prob)

elif page == "Cost-Effectiveness":
    st.title("Cost-Effectiveness Analysis")
    st.write("Comparing the financial efficiency of different treatment paths.")
    
    cost_df = pd.read_csv('reports/cost_effectiveness_analysis.csv')
    st.dataframe(cost_df)
    
    st.subheader("Cost per Successful Outcome")
    fig, ax = plt.subplots()
    sns.barplot(data=cost_df, x='Treatment_Type', y='Cost_Per_Success', palette='magma', ax=ax)
    st.pyplot(fig)
    
    st.info("Advanced treatments show higher upfront costs but potentially better long-term ROI in specific patient subgroups.")

elif page == "Model Insights":
    st.title("Model Interpretability")
    st.write("Understanding the key drivers behind the model's predictions using SHAP values.")
    
    st.subheader("Top 10 Influential Features")
    if os.path.exists('reports/figures/shap_summary.png'):
        image = Image.open('reports/figures/shap_summary.png')
        st.image(image, caption='SHAP Summary Plot')
    else:
        st.warning("SHAP summary plot not found. Please run the modeling script first.")
    
    st.markdown("""
    ### Key Takeaways:
    - **Age** is a significant driver, with older patients generally having different risk profiles.
    - **Treatment Type** (specifically Advanced/Experimental) strongly influences positive outcomes.
    - **Systolic Blood Pressure** and **Smoking Status** are major clinical risk factors.
    - **Lifestyle Index** (activity and non-smoking) correlates with better treatment receptivity.
    """)
