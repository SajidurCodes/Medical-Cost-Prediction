# 🏥 Medical Insurance Cost Prediction

An end-to-end Machine Learning project that predicts individual medical insurance costs using demographic and lifestyle data.  
This project demonstrates **industry-standard ML practices** including preprocessing pipelines, cross-validation, hyperparameter tuning, model persistence, and deployment readiness. 
**Live Demo:** [🚀 View App on Hugging Face Spaces](https://sajidurcodes-medical-insurance-cost-prediction.hf.space/)

---

## 📌 Problem Statement

Medical insurance costs vary significantly based on factors such as age, BMI, smoking habits, and region.  
The goal of this project is to **build a robust regression model** that accurately predicts insurance charges given user attributes.

---

## 📊 Dataset

- **Source:** Medical Insurance Dataset
- **Target Variable:** `charges`
- **Features:**
  - `age`
  - `sex`
  - `bmi`
  - `children`
  - `smoker`
  - `region`

---

## 🧪 Exploratory Data Analysis (EDA)

- Distribution analysis using histograms and box plots
- Outlier inspection for numerical features
- Correlation analysis between numerical features and insurance charges
- Key observation: **Smoking status and BMI have strong influence on insurance cost**

---

## 🛠️ Feature Engineering

- Created a categorical feature `bmi_category`:
  - Underweight
  - Normal Weight
  - Overweight
  - Obese
- Encoded categorical variables using **One-Hot Encoding**
- Ensured all feature transformations occur **inside a pipeline** to prevent data leakage

---

## 🔄 Data Preprocessing Pipeline

Implemented using `sklearn.Pipeline` and `ColumnTransformer`:

- One-Hot Encoding for categorical features
- Automatic handling of unseen categories
- Unified preprocessing + model workflow

This ensures **training and inference consistency**.

---

## 🤖 Model Selection

### Random Forest Regressor

Chosen because:
- Strong performance on **tabular data**
- Handles **non-linear feature interactions**
- Robust to noise and outliers
- Reduces overfitting through ensemble averaging

---

## 🧠 Model Training & Evaluation

- **Train–Test Split:** 80 / 20
- **Cross-Validation:** 5-Fold CV (R² score)
- **Hyperparameter Tuning:** GridSearchCV

### Evaluation Metrics
- **R² Score**
- **Mean Absolute Error (MAE)**
- **Root Mean Squared Error (RMSE)**

---

## 🔍 Hyperparameter Tuning

Optimized parameters include:
- Number of trees
- Maximum depth
- Minimum samples per split and leaf
- Feature selection strategy

The best-performing model was selected based on cross-validated R² score.

---

## 💾 Model Persistence

- The **entire pipeline** (preprocessing + model) is saved using `pickle`
- Prevents train–serve skew
- Enables easy deployment and reuse

