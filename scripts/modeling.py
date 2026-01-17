import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import shap
import pickle

def feature_engineering(df):
    # 1. BMI: Weight / (Height/100)^2
    df['BMI'] = df['Weight_kg'] / ((df['Height_cm'] / 100) ** 2)
    
    # 2. BP Category (Simplistic stage categorization)
    def categorize_bp(row):
        sys = row['Systolic_BP']
        if sys < 120: return 'Normal'
        elif sys < 130: return 'Elevated'
        elif sys < 140: return 'Stage 1'
        else: return 'Stage 2'
    df['BP_Category'] = df.apply(categorize_bp, axis=1)
    
    # 3. Clinical Risk Score (Age, Smoking, High BP)
    df['Risk_Score'] = (
        (df['Age'] > 60).astype(int) + 
        (df['Smoking_Status'] == 'Current').astype(int) + 
        (df['Systolic_BP'] > 140).astype(int) +
        (df['BMI'] > 30).astype(int)
    )
    
    # 4. Lifestyle Index (Higher is better)
    activity_map = {'Low': 0, 'Moderate': 1, 'High': 2}
    smoking_map = {'Never': 2, 'Former': 1, 'Current': 0}
    df['Lifestyle_Index'] = df['Physical_Activity_Level'].map(activity_map) + df['Smoking_Status'].map(smoking_map)
    
    # 5. Age Groups
    df['Age_Group'] = pd.cut(df['Age'], bins=[0, 30, 45, 60, 100], labels=['Young', 'Adult', 'Middle-Aged', 'Senior'])
    
    print("New features created: BMI, BP_Category, Risk_Score, Lifestyle_Index, Age_Group")
    return df

def train_and_evaluate(df):
    X = df.drop(['Outcome', 'Patient_ID', 'Patient_ID'], axis=1) # Note: Patient_ID occurs twice in drop list for safety
    y = df['Outcome']
    
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ]
    )
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    # 1. XGBoost (Ensemble)
    xgb_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42))
    ])
    
    param_grid_xgb = {
        'classifier__n_estimators': [100, 200],
        'classifier__learning_rate': [0.01, 0.1],
        'classifier__max_depth': [3, 5]
    }
    
    grid_xgb = GridSearchCV(xgb_pipeline, param_grid_xgb, cv=StratifiedKFold(5), scoring='f1', n_jobs=-1)
    grid_xgb.fit(X_train, y_train)
    
    best_xgb = grid_xgb.best_estimator_
    y_pred_xgb = best_xgb.predict(X_test)
    f1_xgb = f1_score(y_test, y_pred_xgb)
    
    print("\nXGBoost Results:")
    print(classification_report(y_test, y_pred_xgb))
    
    # 2. MLP (Neural Network)
    mlp_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', MLPClassifier(max_iter=500, random_state=42))
    ])
    
    param_grid_mlp = {
        'classifier__hidden_layer_sizes': [(50,), (100, 50)],
        'classifier__alpha': [0.0001, 0.001]
    }
    
    grid_mlp = GridSearchCV(mlp_pipeline, param_grid_mlp, cv=StratifiedKFold(5), scoring='f1', n_jobs=-1)
    grid_mlp.fit(X_train, y_train)
    
    best_mlp = grid_mlp.best_estimator_
    y_pred_mlp = best_mlp.predict(X_test)
    f1_mlp = f1_score(y_test, y_pred_mlp)
    
    print("\nMLP Results:")
    print(classification_report(y_test, y_pred_mlp))
    
    # Model Selection
    best_model = best_xgb if f1_xgb >= f1_mlp else best_mlp
    print(f"\nSelected Best Model: {'XGBoost' if best_model == best_xgb else 'MLP'}")
    
    # SHAP Interpretation
    print("\nRunning SHAP interpretation...")
    # SHAP for XGBoost (TreeExplainer) or MLP (KernelExplainer/DeepExplainer)
    # Let's use best_xgb for easier interpretation if possible
    X_test_transformed = best_model.named_steps['preprocessor'].transform(X_test)
    # Get feature names after one-hot encoding
    cat_features = best_model.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    feature_names = numerical_cols + list(cat_features)
    
    if isinstance(best_model.named_steps['classifier'], XGBClassifier):
        explainer = shap.TreeExplainer(best_model.named_steps['classifier'])
        shap_values = explainer.shap_values(X_test_transformed)
    else:
        # For MLP, use a small subset for speed
        explainer = shap.KernelExplainer(best_model.named_steps['classifier'].predict_proba, X_test_transformed[:50])
        shap_values = explainer.shap_values(X_test_transformed[:50])
        
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test_transformed, feature_names=feature_names, show=False)
    plt.savefig('reports/figures/shap_summary.png')
    plt.close()
    
    # Save best model
    os.makedirs('dashboard/models', exist_ok=True)
    with open('dashboard/models/best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
        
    return best_model, feature_names

if __name__ == "__main__":
    df = pd.read_csv('data/healthcare_data_cleaned.csv')
    df = feature_engineering(df)
    train_and_evaluate(df)
