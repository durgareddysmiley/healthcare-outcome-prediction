import json
import os

def create_notebook(filename, cells):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    with open(filename, 'w') as f:
        json.dump(nb, f, indent=2)

# 01_eda.ipynb cells
eda_cells = [
    {"cell_type": "markdown", "metadata": {}, "source": ["# Exploratory Data Analysis\n", "This notebook covers the univariate and bivariate analysis of the healthcare dataset, including cleaning and outlier handling."]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["import pandas as pd\n", "import seaborn as sns\n", "import matplotlib.pyplot as plt\n", "import numpy as np\n", "df = pd.read_csv('../data/healthcare_data_cleaned.csv')\n", "df.head()"]},
    {"cell_type": "markdown", "metadata": {}, "source": ["## Outcome Distribution"]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["sns.countplot(data=df, x='Outcome')\n", "plt.show()"]},
    {"cell_type": "markdown", "metadata": {}, "source": ["## Clinical Metrics Heatmap"]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["plt.figure(figsize=(10,8))\n", "sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap='coolwarm')\n", "plt.show()"]}
]

# 02_statistical_analysis.ipynb cells
stat_cells = [
    {"cell_type": "markdown", "metadata": {}, "source": ["# Statistical Analysis\n", "Hypothesis testing and assumption verification for treatment effectiveness."]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["from scipy import stats\n", "import pandas as pd\n", "df = pd.read_csv('../data/healthcare_data_cleaned.csv')\n", "results = pd.read_csv('../reports/statistical_tests.csv')\n", "results"]}
]

# 03_modeling.ipynb cells
model_cells = [
    {"cell_type": "markdown", "metadata": {}, "source": ["# Modeling and Interpretation\n", "Feature engineering, model training (XGBoost/MLP), and SHAP explainability."]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["import pickle\n", "import pandas as pd\n", "import matplotlib.pyplot as plt\n", "from PIL import Image\n", "# Showing SHAP summary from reports\n", "img = Image.open('../reports/figures/shap_summary.png')\n", "plt.figure(figsize=(12,10))\n", "plt.imshow(img)\n", "plt.axis('off')\n", "plt.show()"]}
]

os.makedirs('notebooks', exist_ok=True)
create_notebook('notebooks/01_eda.ipynb', eda_cells)
create_notebook('notebooks/02_statistical_analysis.ipynb', stat_cells)
create_notebook('notebooks/03_modeling.ipynb', model_cells)

print("Notebooks generated in notebooks/")
