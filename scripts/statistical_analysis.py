import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
import matplotlib.pyplot as plt
import seaborn as sns

def perform_statistical_tests(df):
    results = []
    
    # Hypothesis 1: Treatment Type is associated with Outcome (Categorical vs Categorical)
    # Test: Chi-Squared test
    contingency_table = pd.crosstab(df['Treatment_Type'], df['Outcome'])
    chi2, p_chi2, dof, expected = stats.chi2_contingency(contingency_table)
    
    # Effect Size: Cramer's V
    n = contingency_table.sum().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))
    
    results.append({
        'Test': 'Chi-Squared (Treatment vs Outcome)',
        'Statistic': chi2,
        'p-value': p_chi2,
        'Effect Size (Cramer\'s V)': cramers_v,
        'Conclusion': 'Significant' if p_chi2 < 0.05 else 'Not Significant'
    })
    
    # Hypothesis 2: Age differs between patients with Outcome 0 and Outcome 1 (Continuous vs Binary)
    # Test: Independent Samples T-test
    group0 = df[df['Outcome'] == 0]['Age']
    group1 = df[df['Outcome'] == 1]['Age']
    
    # Assumption Check: Normality (Shapiro-Wilk)
    _, p_norm0 = stats.shapiro(group0)
    _, p_norm1 = stats.shapiro(group1)
    
    # Assumption Check: Homogeneity of Variance (Levene)
    _, p_levene = stats.levene(group0, group1)
    
    # T-test (Welch's if variances not equal)
    t_stat, p_t = stats.ttest_ind(group0, group1, equal_var=(p_levene > 0.05))
    
    # Effect Size: Cohen's d
    d = (group1.mean() - group0.mean()) / np.sqrt((group1.std()**2 + group0.std()**2) / 2)
    
    results.append({
        'Test': 'T-test (Age vs Outcome)',
        'Statistic': t_stat,
        'p-value': p_t,
        'Effect Size (Cohen\'s d)': d,
        'Conclusion': 'Significant' if p_t < 0.05 else 'Not Significant',
        'Assumptions': f"Normality: {p_norm0:.3f}, {p_norm1:.3f}; Levene: {p_levene:.3f}"
    })
    
    # Hypothesis 3: Systolic BP differs across Treatment Types (Continuous vs Multiclass)
    # Test: One-way ANOVA
    # Assumption Check: Normality and Homogeneity of Variance
    groups = [df[df['Treatment_Type'] == t]['Systolic_BP'] for t in df['Treatment_Type'].unique()]
    f_stat, p_f = stats.f_oneway(*groups)
    
    # Effect Size: Eta-squared
    # Using OLS for better reporting
    model = ols('Systolic_BP ~ C(Treatment_Type)', data=df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    eta_sq = anova_table['sum_sq'][0] / (anova_table['sum_sq'][0] + anova_table['sum_sq'][1])
    
    results.append({
        'Test': 'ANOVA (Systolic BP vs Treatment Type)',
        'Statistic': f_stat,
        'p-value': p_f,
        'Effect Size (Eta-sq)': eta_sq,
        'Conclusion': 'Significant' if p_f < 0.05 else 'Not Significant'
    })
    
    results_df = pd.DataFrame(results)
    print("\nStatistical Test Results:")
    print(results_df)
    results_df.to_csv('reports/statistical_tests.csv', index=False)
    
    return results_df

if __name__ == "__main__":
    df = pd.read_csv('data/healthcare_data_cleaned.csv')
    perform_statistical_tests(df)
