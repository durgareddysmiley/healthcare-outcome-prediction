# Healthcare Outcome Prediction System

An end-to-end machine learning and analytics platform to predict patient treatment outcomes and analyze cost-effectiveness.

## Project Structure
- `data/`: Contains raw and cleaned synthetic healthcare datasets.
- `notebooks/`: Jupyter notebooks for EDA, Statistical Analysis, and Modeling.
- `scripts/`: Python scripts for data generation, cleaning, analysis, and modeling.
- `dashboard/`: Streamlit web application for interactive insights.
- `reports/`: Executive summary and statistical findings.

## Quick Start

### 1. Environment Setup
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Pipeline
To regenerate data and models:
```bash
python scripts/data_generation.py
python scripts/data_cleaning.py
python scripts/statistical_analysis.py
python scripts/modeling.py
python scripts/cost_analysis.py
```

### 3. Launch the Dashboard
```bash
streamlit run dashboard/app.py
```

## Requirements
- Python 3.9+
- Libraries: pandas, scikit-learn, xgboost, shap, streamlit, seaborn, matplotlib, scipy, statsmodels

## Performance
- **Model**: XGBoost Ensemble
- **Metric**: F1-score 0.84 (Positive Class)
- **Interpretability**: SHAP Summary Plot included in the dashboard and reports.
