# Student Grade Prediction — Regression Modeling Study

> Predicting students' final Portuguese language grades (G3) using demographic, family, and lifestyle features from the UCI Student Alcohol Consumption dataset.

---

## Overview

This project demonstrates a complete end-to-end machine learning pipeline applied to an education dataset. The goal is to identify which student background and behavioral factors most influence academic performance and to benchmark multiple regression models against each other.

**Dataset:** [Student Alcohol Consumption — Kaggle](https://www.kaggle.com/datasets/uciml/student-alcohol-consumption)  
**Target variable:** `G3` — final period grade (0–20 scale)  
**Records:** 649 students · 33 features

---

## Results

| Model | Feature Set | R² | MAE | RMSE |
|---|---|---|---|---|
| **Linear Regression** | G2, G1, higher, studytime, Dalc, failures | **0.864** | **0.735** | **1.151** |
| Neural Network (MLP) | G2, G1, higher, studytime, Dalc, failures, Walc | 0.864 | 0.719 | 1.151 |
| Polynomial Regression (deg-2) | G2, G1, higher, studytime, failures | 0.857 | 0.766 | 1.182 |

**Key finding:** Linear Regression with 6 carefully selected features matches Neural Network performance while remaining fully interpretable — demonstrating that simpler models often win on small tabular datasets.

---

## Pipeline

```
Raw CSV
  │
  ├─ 1. Data Loading & Inspection       — shape, dtypes, null check
  ├─ 2. Type Segregation                — separate categorical / numeric
  ├─ 3. Label Encoding                  — LabelEncoder on categorical columns
  ├─ 4. Correlation Analysis            — Pearson r vs G3 for all features
  ├─ 5. Feature Selection               — keep |r| > 0.2 (9 features retained)
  ├─ 6. Exploratory Visualization       — boxplots & scatter plots
  ├─ 7. Feature Ablation (5 subsets)    — systematic feature set comparison
  ├─ 8. Model Training & Evaluation     — Linear · Polynomial · MLP
  └─ 9. Results Visualization           — grouped bar charts with best-model annotation
```

---

## Feature Importance (Pearson Correlation with G3)

| Feature | r | Direction |
|---|---|---|
| G2 (2nd period grade) | 0.919 | ↑ Strong positive |
| G1 (1st period grade) | 0.826 | ↑ Strong positive |
| higher (wants higher edu) | 0.332 | ↑ Positive |
| studytime | 0.250 | ↑ Positive |
| Medu (mother's education) | 0.240 | ↑ Positive |
| failures (past failures) | −0.393 | ↓ Strong negative |
| school | −0.284 | ↓ Negative |
| Dalc (daily alcohol) | −0.205 | ↓ Negative |

---

## Models Compared

### Linear Regression
Baseline model. Interpretable coefficients, no hyperparameters. Achieved the best overall R² (0.864) with the smallest justified feature set.

### Polynomial Regression (degree-2)
Expands features into pairwise interactions and squared terms. Performed slightly worse than linear — degree-2 expansion overfits on 649 records.

### MLP Neural Network
`MLPRegressor` with default scikit-learn settings. Matched linear performance on the best feature set but required more tuning (convergence warnings at 200 iterations). No meaningful gain over linear regression.

---

## Project Structure

```
student-grade-forecast-ml.ipynb          — main notebook (full pipeline + visualisations)
```

---

## Tech Stack

| Category | Libraries |
|---|---|
| Data manipulation | `pandas`, `NumPy` |
| Machine learning | `scikit-learn` (LinearRegression, PolynomialFeatures, MLPRegressor, LabelEncoder) |
| Visualisation | `matplotlib`, `seaborn` |
| Environment | Python 3.11 · Kaggle Kernel |

---

## Skills Demonstrated

- Exploratory Data Analysis (EDA)
- Categorical encoding & feature engineering
- Correlation-based feature selection
- Regression modelling & hyperparameter-free benchmarking
- Systematic feature ablation study
- Model evaluation (MAE, MSE, RMSE, R²)
- Data visualisation & storytelling

---

## How to Run

1. Open the notebook on [Kaggle](https://www.kaggle.com/) with the `student-alcohol-consumption` dataset attached, **or**
2. Clone this repo and run locally:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook student-grade-forecast-ml.ipynb
```

Make sure the dataset CSV files are available at the path referenced in the notebook, or update the path to your local copy.

---

## Dataset Reference

P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* In A. Brito and J. Teixeira Eds., Proceedings of 5th Annual Future Business Technology Conference (FUBUTEC 2008), pp. 5-12, Porto, Portugal, April 2008.

---
