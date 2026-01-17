import pandas as pd
import numpy as np
import os

# Set seed for reproducibility
np.random.seed(42)

def generate_healthcare_data(n_samples=2000):
    # Demographics
    patient_ids = [f"P{str(i).zfill(5)}" for i in range(1, n_samples + 1)]
    age = np.random.normal(55, 15, n_samples).astype(int)
    age = np.clip(age, 18, 90)
    gender = np.random.choice(['Male', 'Female'], n_samples)
    ethnicity = np.random.choice(['Caucasian', 'African American', 'Hispanic', 'Asian', 'Other'], n_samples)
    
    # Lifestyle
    smoking_status = np.random.choice(['Never', 'Former', 'Current'], n_samples, p=[0.5, 0.3, 0.2])
    alcohol_consumption = np.random.choice(['None', 'Moderate', 'High'], n_samples, p=[0.4, 0.4, 0.2])
    physical_activity = np.random.choice(['Low', 'Moderate', 'High'], n_samples, p=[0.3, 0.5, 0.2])
    
    # Clinical Measurements
    height_cm = np.round(np.random.normal(170, 10, n_samples), 1)
    weight_kg = np.round(np.random.normal(80, 15, n_samples), 1)
    
    # BMI (to be engineered later, but let's have base data)
    systolic_bp = np.random.normal(130, 20, n_samples).astype(int)
    diastolic_bp = np.random.normal(85, 12, n_samples).astype(int)
    cholesterol_level = np.random.normal(200, 40, n_samples).astype(int)
    glucose_level = np.random.normal(100, 30, n_samples).astype(int)
    
    # Treatment and Cost
    treatment_type = np.random.choice(['Standard', 'Advanced', 'Experimental'], n_samples)
    
    # Base cost depending on treatment
    cost_base = {'Standard': 5000, 'Advanced': 12000, 'Experimental': 25000}
    treatment_cost = [cost_base[t] + np.random.normal(1000, 500) for t in treatment_type]
    
    # Healthcare visits (last 12 months)
    hospital_visits = np.random.poisson(2, n_samples)
    
    # Outcome (target) - influenced by factors
    # Weighted linear combination + some noise + treatment effect
    logit = (
        0.05 * (age - 55) + 
        0.1 * (systolic_bp - 130) / 20 + 
        0.08 * (cholesterol_level - 200) / 40 +
        (smoking_status == 'Current') * 1.5 +
        (physical_activity == 'Low') * 1.0 -
        (treatment_type == 'Advanced') * 2.0 -
        (treatment_type == 'Experimental') * 3.5 +
        np.random.normal(0, 1.5, n_samples)
    )
    
    prob = 1 / (1 + np.exp(logit)) # Outcome 1 = Positive/Success (lower logit means better outcome)
    outcome = (prob > 0.5).astype(int)
    
    # Introduce missing values (Requirement: Implement strategy for missing values)
    data = pd.DataFrame({
        'Patient_ID': patient_ids,
        'Age': age,
        'Gender': gender,
        'Ethnicity': ethnicity,
        'Smoking_Status': smoking_status,
        'Alcohol_Consumption': alcohol_consumption,
        'Physical_Activity_Level': physical_activity,
        'Height_cm': height_cm,
        'Weight_kg': weight_kg,
        'Systolic_BP': systolic_bp,
        'Diastolic_BP': diastolic_bp,
        'Cholesterol_mgDL': cholesterol_level,
        'Glucose_mgDL': glucose_level,
        'Treatment_Type': treatment_type,
        'Hospital_Visits_12m': hospital_visits,
        'Treatment_Cost': treatment_cost,
        'Outcome': outcome
    })
    
    # Introduce outliers in Systolic_BP and Weight
    outlier_indices = np.random.choice(n_samples, 20, replace=False)
    data.loc[outlier_indices, 'Systolic_BP'] = np.random.uniform(220, 260, 20)
    data.loc[outlier_indices[:10], 'Weight_kg'] = np.random.uniform(200, 250, 10)
    
    # Introduce missing values in 5% of entries for key clinical metrics
    for col in ['Cholesterol_mgDL', 'Glucose_mgDL', 'Systolic_BP', 'Weight_kg']:
        data.loc[data.sample(frac=0.05).index, col] = np.nan
        
    return data

if __name__ == "__main__":
    os.makedirs('data', exist_ok=True)
    df = generate_healthcare_data()
    df.to_csv('data/healthcare_data.csv', index=False)
    print(f"Generated {len(df)} records in data/healthcare_data.csv")
