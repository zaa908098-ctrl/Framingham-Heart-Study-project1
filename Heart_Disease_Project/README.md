# Framingham Heart Study — Cardiovascular Risk & Blood Pressure Analytics

> **Author:** Abdallah Ramadan  
> **Domain:** Clinical Machine Learning (Regression, Regularization, Binary Classification & Unsupervised Clustering)  
> **Dataset:** Framingham Heart Study (`4,240` patient records | `16` raw attributes -> `18` processed features)

---

## 1. Project Overview

This repository implements an end-to-end clinical data science pipeline on the **Framingham Heart Study** dataset. Rather than focusing on a single prediction target, the workflow investigates cardiovascular health from three complementary angles:

1. **Continuous Physiological Modeling (`sysBP`):** Predicting Systolic Blood Pressure using **Ordinary Least Squares (Linear Regression)** alongside **L2-regularized (Ridge)** and **L1-regularized (Lasso)** linear models to evaluate coefficient shrinkage and generalization error.
2. **Long-Term Risk Classification (`TenYearCHD`):** Estimating 10-year Coronary Heart Disease risk via **Logistic Regression**, evaluated across Accuracy, Precision, Recall, F1-Score, and Confusion Matrix diagnostics.
3. **Unsupervised Cohort Discovery:** Applying **K-Means Clustering (`K=2`)** across standardized clinical indicators to uncover natural patient risk groupings without label supervision.

---

## 2. Repository Layout

```text
Heart_Disease_Project/
├── data/
│   ├── framingham_heart_study.csv        # Raw clinical dataset (4,240 x 16)
│   └── framingham_clean.csv              # Imputed & one-hot encoded dataset (4,240 x 18)
├── notebooks/
│   └── Framingham_Heart_Study_project.ipynb  # Interactive analysis & model execution
├── src/
│   └── run_analysis.py                   # Modular Python script replicating the full pipeline
├── results/
│   ├── target_dist.png                   # Class balance visualization (TenYearCHD)
│   ├── heatmap.png                       # Inter-feature correlation matrix
│   ├── outliers.png                      # Distribution & outlier boxplots
│   ├── confusion_matrix.png              # Logistic Regression test set confusion matrix
│   └── clusters.png                      # K-Means (K=2) Age vs. Systolic BP clusters
├── report/
│   └── Framingham_Heart_Study_Report.docx # Formatted analytical report with figures & tables
├── requirements.txt                      # Python package dependencies
└── README.md                             # Project documentation & benchmark summary
```

---

## 3. Data Preparation & Feature Engineering

* **Deduplication & Missing-Value Imputation:** Checked for duplicate entries (`0` found) and imputed missing values using **median** for continuous clinical measurements (`glucose`, `totChol`, `cigsPerDay`, `BMI`, `heartRate`) and **mode** for categorical indicators (`education`, `BPMeds`), reducing missing entries from `645` to `0`.
* **Categorical Encoding:** Applied One-Hot Encoding (`drop_first=True`) on the ordinal `education` feature, expanding the feature space cleanly from `16` to `18` columns.
* **Standardization & Partitioning:** Standardized predictor matrices with `StandardScaler` and partitioned both supervised tasks using an **80% / 20% train-test split** (`random_state=42`, yielding `3,392` training and `848` testing samples).

---

## 4. Experimental Results Summary

### A. Systolic Blood Pressure (`sysBP`) Regression — Linear vs. Regularized Models

| Model | Regularization | Hyperparameter | MSE | RMSE (mmHg) | R² Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression (OLS)** | None | — | 136.44 | 11.68 | 0.69 |
| **Ridge Regression** | L2 Penalty | `alpha = 1.0` | 136.43 | 11.68 | 0.69 |
| **Lasso Regression** | L1 Penalty | `alpha = 0.1` | **135.83** | **11.65** | **0.69** |

* **Takeaway:** All three models account for **69%** of variance in systolic blood pressure. **Lasso Regression (`alpha=0.1`)** achieved the lowest test error (`MSE = 135.83`, `RMSE = 11.65`) by attenuating low-impact predictors, while **Ridge (`alpha=1.0`)** maintained stable L2 shrinkage nearly identical to OLS.

### B. 10-Year CHD Classification & Unsupervised Clustering

| Task | Algorithm | Key Evaluation Metrics |
| :--- | :--- | :--- |
| **Binary Classification (`TenYearCHD`)** | Logistic Regression | **Accuracy:** `0.86` \| **Precision:** `0.59` \| **Recall:** `0.08` \| **F1-Score:** `0.14` |
| **Unsupervised Segmentation** | K-Means (`K = 2`) | **Silhouette Score:** `0.19` (separates normotensive vs. hypertensive risk groups) |

---

## 5. How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run via Jupyter Notebook:**
   Open `notebooks/Framingham_Heart_Study_project.ipynb` and execute cells sequentially.
3. **Run via Standalone Python Script:**
   ```bash
   python src/run_analysis.py
   ```
