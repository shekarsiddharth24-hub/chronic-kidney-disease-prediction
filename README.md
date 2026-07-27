# 🩺 Chronic Kidney Disease Prediction using Machine Learning

A Machine Learning project that predicts **Chronic Kidney Disease (CKD)** using clinical patient data. This project demonstrates an end-to-end ML pipeline including data preprocessing, exploratory data analysis, handling missing values, class balancing with SMOTE, model training, and evaluation using multiple classification algorithms.

---

## 📌 Project Overview

Chronic Kidney Disease (CKD) is a progressive condition that can lead to kidney failure if not detected early. This project leverages machine learning algorithms to classify whether a patient has CKD based on clinical parameters.

The workflow includes:

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Missing Value Handling
- Feature Engineering
- Data Scaling
- Class Imbalance Handling (SMOTE)
- Model Training
- Cross Validation
- Model Evaluation
- Feature Importance Analysis

---

## 📂 Dataset

The project uses the **Chronic Kidney Disease Dataset** available from:

- UCI Machine Learning Repository
- Kaggle

### Dataset Information

- **Instances:** ~400
- **Features:** 24
- **Target Variable:** CKD / Not CKD

### Sample Features

**Numerical**
- Age
- Blood Pressure
- Blood Glucose Random
- Blood Urea
- Serum Creatinine
- Hemoglobin
- Packed Cell Volume

**Categorical**
- Hypertension
- Diabetes Mellitus
- Appetite
- Pedal Edema

---

## 🛠️ Data Preprocessing

The following preprocessing steps were performed:

- Removed unwanted characters (`?`, tabs, spaces)
- Converted numeric columns to proper data types
- Removed unnecessary columns
- Median imputation for numerical features
- Mode imputation for categorical features
- One-Hot Encoding
- Label Encoding
- StandardScaler normalization

---

## ⚖️ Handling Imbalanced Data

The dataset contained class imbalance.

To address this:

- **SMOTE (Synthetic Minority Over-sampling Technique)** was used.
- Applied within the ML pipeline to prevent data leakage.

---

## 🤖 Machine Learning Models

The following classification models were implemented:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

---

## 🔍 Model Validation

Model robustness was evaluated using:

- Stratified K-Fold Cross Validation (k = 5)

This helps:

- Maintain class distribution
- Reduce overfitting
- Produce reliable evaluation scores

---

## 📊 Evaluation Metrics

The models were evaluated using:

- Precision
- Recall
- F1-Score
- ROC-AUC Score

Since this is a healthcare application, **Recall** was considered one of the most important metrics to minimize false negatives.

---

## 📈 Results

| Model | Recall | ROC-AUC |
|--------|--------|----------|
| Logistic Regression | 1.00 | 1.00 |
| Random Forest | 0.99 | 1.00 |
| KNN | 1.00 | 1.00 |
| Gradient Boosting | 0.99 | 1.00 |
| SVM | 1.00 | 1.00 |
| Decision Tree | 0.97 | 0.95 |

### 🏆 Best Performing Model

**Logistic Regression**

- Recall: **1.00**
- ROC-AUC: **1.00**

---

## 📌 Important Features

Tree-based models identified the following important features:

- Hemoglobin
- Specific Gravity
- Packed Cell Volume
- Red Blood Cell Count
- Serum Creatinine

These features are clinically significant indicators of kidney health.

---

## 📉 Confusion Matrix

Best model performance:

- True Positives: 30
- True Negatives: 50
- False Positives: 0
- False Negatives: 0

---

## 💻 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Matplotlib
- Seaborn
- Jupyter Notebook

---

## 📁 Project Structure

```
CKD-Prediction/
│
├── data/
│   └── kidney_disease.csv
│
├── notebooks/
│   └── CKD_Prediction.ipynb
│
├── models/
│
├── images/
│
├── README.md
│
└── requirements.txt
```

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/yourusername/CKD-Prediction.git
```

Move into the project folder

```bash
cd CKD-Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the notebook

```bash
jupyter notebook
```

---

## 📌 Future Improvements

- Hyperparameter Tuning (GridSearchCV)
- Deep Learning Models
- Web Application Deployment (Flask/Streamlit)
- Testing on Larger Datasets
- External Validation
- Explainable AI (SHAP/LIME)

---

## ⚠️ Limitations

- Small dataset
- Possible overfitting
- Risk of data leakage
- Synthetic samples generated using SMOTE
- No external validation
- No real-world deployment

---

## 🎯 Applications

- Early CKD Detection
- Clinical Decision Support Systems
- Healthcare Analytics
- Medical Research

---

## 📚 References

- UCI Machine Learning Repository
- Kaggle
- Scikit-learn Documentation
- Imbalanced-learn Documentation

---

## 👨‍💻 Author

**Your Name**

If you found this project useful, feel free to ⭐ the repository.
