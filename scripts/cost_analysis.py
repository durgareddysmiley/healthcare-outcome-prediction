import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

def perform_cost_analysis(df):
    # Success is Outcome == 1
    # Cost is Treatment_Cost
    
    analysis = df.groupby('Treatment_Type').agg({
        'Outcome': ['mean', 'count', 'sum'],
        'Treatment_Cost': ['mean', 'std', 'sum']
    })
    
    analysis.columns = ['_'.join(col).strip() for col in analysis.columns.values]
    
    # Cost per successful outcome
    analysis['Cost_Per_Success'] = analysis['Treatment_Cost_sum'] / analysis['Outcome_sum']
    
    # Potential savings: What if everyone had the most "effective" (lowest cost per success) treatment?
    # This is a bit complex for a simple script, but let's report the comparison
    
    print("\nCost-Effectiveness Analysis:")
    print(analysis[['Outcome_mean', 'Treatment_Cost_mean', 'Cost_Per_Success']])
    
    os.makedirs('reports', exist_ok=True)
    analysis.to_csv('reports/cost_effectiveness_analysis.csv')
    
    # Visualization
    plt.figure(figsize=(10, 6))
    sns.barplot(x=analysis.index, y=analysis['Cost_Per_Success'], palette='magma')
    plt.title('Cost per Successful Treatment Outcome')
    plt.ylabel('Cost (USD)')
    plt.savefig('reports/figures/cost_per_success.png')
    plt.close()
    
    return analysis

if __name__ == "__main__":
    df = pd.read_csv('data/healthcare_data_cleaned.csv')
    perform_cost_analysis(df)
