# Retail Customer Churn Prediction System

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://gradio.app/)

## Project Overview
This project is an end-to-end **Customer Churn Prediction System** developed as a Senior Design Project. Unlike traditional snapshot-based models, this system leverages the **Temporal Fusion Transformer (TFT)** to analyze sequential customer behavior across **118 million transaction records**.

The pipeline features a high-performance ETL using **DuckDB**, automated hyperparameter tuning via **Genetic Algorithms (NSGA-II)**, and explainable AI (XAI) modules. The primary goal was to maximize **Recall** to identify at-risk customers proactively.

## Key Features
* **Time-Series Modeling:** Uses **Temporal Fusion Transformer (TFT)** to capture long-term dependencies and short-term behavioral shifts.
* **Big Data ETL:** Processes 118M+ rows using **DuckDB** for memory-efficient SQL operations.
* **Sliding Window Strategy:** Implements a strict temporal cutoff logic to prevent data leakage.
* **Evolutionary Optimization:** Hyperparameters tuned using **Genetic Algorithms** (Optuna NSGA-II sampler).
* **Interpretability:** Integrated **SHAP**, **LIME**, and **Attention Weights** to explain churn drivers.

## Model Performance & Results

The model was optimized to prioritize **Recall** (catching as many churners as possible) over Precision, as the cost of a missed churner (False Negative) is significantly higher than a false alarm in retention marketing.

### 1. Classification Report
The final model achieves a **78% Recall** for the Churn class. This means the system successfully identifies nearly 8 out of 10 customers who are about to leave.

![Classification Report](classification_report.png)

### 2. Confusion Matrix
At the optimized threshold, the model correctly identified **47,247** churners (True Positives). While there is a trade-off in False Positives, this ensures broad coverage for retention campaigns.

![Confusion Matrix](confusion_matrix.png)

### 3. ROC Curve & Threshold Optimization
We analyzed the ROC Curve to select an optimal decision threshold of **0.39** (shifted from the default 0.50). This adjustment maximized the F1-Score and Recall balance, achieving an **ROC-AUC of 0.80**.

![ROC Curve](roc_curve.png)

# Project Structure
* `01_data_cleaning.ipynb`: ETL pipeline using DuckDB to clean raw data and handle outliers.
* `02_graphics.ipynb`: Exploratory Data Analysis (EDA) and initial visualizations.
* `03_data_info.ipynb`: Statistical summary and data quality checks.
* `04_tft_pipeline.ipynb`: Main model training, TFT implementation, and Genetic Algorithm optimization.
* `05_dashboard.ipynb`: Interactive **Gradio** dashboard for model serving and interpretability.

# Tech Stack
* **Language:** Python 3.10
* **Deep Learning:** PyTorch, PyTorch Forecasting, PyTorch Lightning
* **Data Engineering:** DuckDB, Pandas, NumPy, Parquet
* **Optimization:** Optuna (NSGA-II)
* **Visualization:** Matplotlib, Gradio

# How to Run
1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/retail-churn-prediction-tft.git](https://github.com/your-username/retail-churn-prediction-tft.git)
    ```
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run the pipeline:**
    Start with `01_data_cleaning.ipynb` to process the raw data or proceed to `04_tft_pipeline.ipynb`.

# Contributors
* **Kerem Albayrak**
* Halil Sağlam
* Umut Can
* Onat Kaan Atılgan

---
*Note: Data used in this project is anonymized and strictly confidential under NDA protocols.*