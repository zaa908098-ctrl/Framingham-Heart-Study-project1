# Framingham Heart Study: End-to-End Machine Learning Analysis

An end-to-end machine learning pipeline analyzing the **Framingham Heart Study** dataset (`4,240` patient records) to predict **Systolic Blood Pressure (`sysBP`)** via regression, classify **10-Year Coronary Heart Disease (`TenYearCHD`)** risk via binary classification, and segment patients into clinical risk profiles using unsupervised **K-Means clustering**.

---

## 📁 Repository Structure

```text
├── data/
│   ├── framingham_heart_study.csv   # Raw dataset (4,240 rows × 16 columns)
│   └── framingham_clean.csv         # Preprocessed & encoded dataset (4,240 rows × 18 columns)
├── notebooks/
│   └── Framingham_Heart_Study.ipynb # Complete Google Colab notebook
├── results/
│   ├── target_dist.png              # Target class distribution (TenYearCHD)
│   ├── heatmap.png                  # Feature correlation matrix
│   ├── outliers.png                 # Box plots for continuous clinical features
│   ├── confusion_matrix.png         # Logistic Regression confusion matrix
│   ├── elbow.png                    # Elbow Method curve (Inertia vs. K)
│   └── clusters.png                 # K-Means patient risk segmentation (Age vs. sysBP)
├── project_report.pdf               # Full academic project report & Google Colab link
└── README.md                        # Project overview and documentation
```

---

## 🛠️ Methodology & Pipeline

1. **Data Cleaning & Preprocessing:**
   - Removed duplicate records and handled **645 missing values** using **median imputation** for continuous variables (to resist clinical outliers) and **mode imputation** for categorical variables.
   - Applied **One-Hot Encoding** (`pd.get_dummies(..., drop_first=True)`) to the multi-level `education` feature to prevent ordinal assumptions and avoid multicollinearity.
   - Standardized all features using **`StandardScaler`** ($\mu = 0, \sigma = 1$) and split the data into **80% training (`3,392`)** and **20% testing (`848`)** sets (`random_state=42`).

2. **Exploratory Data Analysis (EDA):**
   - Identified significant **class imbalance** in `TenYearCHD` (`84.8%` healthy vs. `15.2%` CHD risk).
   - Detected a strong positive correlation ($r = 0.78$) between systolic (`sysBP`) and diastolic (`diaBP`) blood pressure.
   - Examined clinical outliers (e.g., extreme glucose and cholesterol levels) and retained them as genuine high-risk patient profiles.

3. **Machine Learning Modeling:**
   - **Regression (`sysBP` Prediction):** Compared Ordinary Least Squares (`LinearRegression`), `Ridge` ($L_2$), and `Lasso` ($L_1$).
   - **Classification (`TenYearCHD` Risk):** Trained a `LogisticRegression` classifier and analyzed the **Precision-Recall Trade-off** caused by class imbalance.
   - **Clustering (Patient Segmentation):** Used the **Elbow Method** (plotting Inertia vs. $K$ for $K = 1 \dots 10$) alongside clinical domain knowledge to determine **$K = 2$**, then fitted `KMeans` across all 17 standardized features.

---

## 📊 Key Results Summary

### 1. Regression Models (`sysBP`)
| Model | MSE | RMSE (mmHg) | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | `136.44` | `11.68` | `0.69` |
| **Ridge Regression ($\alpha=1.0$)** | `136.43` | `11.68` | `0.69` |
| **Lasso Regression ($\alpha=0.1$)** | **`135.83`** | **`11.65`** | **`0.69`** |

### 2. Classification Model (`TenYearCHD`)
| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.86` | `0.59` | `0.08` | `0.14` |

### 3. Clustering Model (`K-Means`)
- **Optimal $K$ Selection:** Determined **$K = 2$** using the **Elbow Method** (`elbow.png`) and clinical risk grouping.
- **Silhouette Score:** **`0.19`**, successfully separating patients into a **lower-risk cluster** (younger age, normal `sysBP`) and a **higher-risk cluster** (older age, elevated `sysBP`).

---

## 🚀 How to Run

1. Clone this repository or open the notebook directly in **Google Colab** (link provided in `project_report.pdf`).
2. Ensure the required libraries are installed:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Run all cells sequentially to reproduce the cleaned dataset, evaluation metrics, and saved visualizations in `results/`.