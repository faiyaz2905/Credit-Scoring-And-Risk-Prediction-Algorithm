# Credit-Scoring-And-Risk-Prediction-Algorithm

A robust credit risk prediction pipeline built as a Machine Learning final project. This repository implements an ensemble model (LightGBM, CatBoost, and Logistic Regression) with Platt calibration, SHAP explainability, and Isolation Forest anomaly detection.

## 🚀 Project Structure

The project is organized into four sequential Jupyter notebooks:

1.  **`1.Data_cleaning.ipynb`**: Handles raw data loading, multi-table aggregation (Bureau, Previous Apps, POS/Cash, etc.), missing value imputation, and feature encoding.
2.  **`2.Model_Training.ipynb`**: Trains the core machine learning models, performs hyperparameter tuning, and saves artifacts for the production pipeline.
3.  **`3.Pipeline.ipynb`**: A self-contained inference engine that encapsulates cleaning, alignment, anomaly detection, and ensemble scoring into a single `CreditRiskPipeline` class.
4.  **`4.Model_Evaluation.ipynb`**: Industry-standard assessment including ROC-AUC, PR-AUC, KS-Statistic, Gini Coefficient, Decile Analysis, and SHAP Global Feature Importance.

## 🛠️ Key Features

*   **Ensemble Scoring**: Weighted combination of gradient boosting and linear models for superior performance.
*   **Calibration**: Platt Scaling to convert raw model outputs into reliable Probabilities of Default (PD).
*   **Risk Bands**: Automated mapping of credit scores (100–600) to risk categories (A–E).
*   **Anomaly Detection**: Integrated Isolation Forest to flag unusual applicant profiles.
*   **Explainability**: Global and local risk drivers identified via SHAP.

## 💻 Web Application
Includes a Flask-based web application (`demo/`) for interactive batch credit scoring and risk visualization.

## 📊 Data Access
The raw datasets for this project are from the [Kaggle Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) competition. Due to GitHub's file size limits (100MB per file), the full multi-gigabyte CSV files are not included in this repository.

**To run the notebooks from scratch:**
1. Download the data from the link above.
2. Place the CSV files in the root directory.

## ⚡ Quick Start (No Data Required)
You can still run predictions using the pre-trained models included in the `artifacts2/` folder:
1. Open **`3.Pipeline.ipynb`**.
2. Run the `CreditRiskPipeline` class cells.
3. You can pass any sample data dictionary (formatted like `application_test.csv`) to the `predict()` method to see the score and risk band immediately.
