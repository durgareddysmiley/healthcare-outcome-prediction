import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import os

def clean_data(input_path, output_path):
    df = pd.read_csv(input_path)
    print(f"Initial shape: {df.shape}")
    
    # 1. Handling Outliers in Systolic_BP and Weight_kg
    # Using IQR or fixed clinical thresholds
    # Let's use fixed clinical thresholds for better domain alignment
    # Systolic_BP > 200 is very high, let's cap it or remove extreme outliers logic
    # In this case, I'll cap them at the 99th percentile to keep the data points but normalize them
    for col in ['Systolic_BP', 'Weight_kg']:
        upper_limit = df[col].quantile(0.99)
        lower_limit = df[col].quantile(0.01)
        # For clinical data, we might want to cap rather than drop to preserve other patient info
        df[col] = np.where(df[col] > upper_limit, upper_limit, df[col])
        df[col] = np.where(df[col] < lower_limit, lower_limit, df[col])
        print(f"Capped outliers for {col} at {upper_limit:.1f} (upper) and {lower_limit:.1f} (lower)")

    # 2. Handling Missing Values using MICE (IterativeImputer)
    # We only impute numerical columns for MICE
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude Outcome (target) and Patient_ID (non-informative)
    cols_to_impute = [c for c in numeric_cols if c not in ['Outcome', 'Patient_ID']]
    
    imputer = IterativeImputer(random_state=42)
    df_imputed = df.copy()
    df_imputed[cols_to_impute] = imputer.fit_transform(df[cols_to_impute])
    
    # Check for remaining missing values
    print("Missing values after imputation:")
    print(df_imputed.isnull().sum())
    
    # 3. Save cleaned data
    df_imputed.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path}")
    
    return df_imputed

def perform_eda(df):
    os.makedirs('reports/figures', exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # Univariate Distribution of Outcome
    plt.figure(figsize=(8, 6))
    sns.countplot(data=df, x='Outcome', palette='viridis')
    plt.title('Distribution of Patient Outcomes')
    plt.savefig('reports/figures/outcome_distribution.png')
    plt.close()
    
    # Age vs Outcome
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='Outcome', y='Age', palette='Set2')
    plt.title('Age Distribution by Outcome')
    plt.savefig('reports/figures/age_vs_outcome.png')
    plt.close()
    
    # Correlation Heatmap
    plt.figure(figsize=(12, 10))
    corr = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap of Clinical and Demographic Features')
    plt.savefig('reports/figures/correlation_heatmap.png')
    plt.close()
    
    # Treatment Type vs Outcome
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='Treatment_Type', hue='Outcome', palette='magma')
    plt.title('Treatment Type Impact on Outcome')
    plt.savefig('reports/figures/treatment_vs_outcome.png')
    plt.close()

if __name__ == "__main__":
    df_cleaned = clean_data('data/healthcare_data.csv', 'data/healthcare_data_cleaned.csv')
    perform_eda(df_cleaned)
    print("EDA Visualizations saved in reports/figures/")
