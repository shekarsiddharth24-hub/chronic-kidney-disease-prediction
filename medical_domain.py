 # Importing required libraries for data handling, visualization, and ML
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Sklearn utilities for preprocessing, model building, and evaluation
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Machine Learning Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.calibration import CalibratedClassifierCV

# Handling imbalanced dataset using SMOTE
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline


# -------------------- 1. Dataset Loading & Cleaning --------------------

# Load dataset from CSV file
df = pd.read_csv('kidney_disease.csv')

# Remove unwanted tab spaces and extra whitespace
df.replace(to_replace={'\t': '', ' ': ''}, regex=True, inplace=True)

# Replace '?' (missing values indicator) with NaN
df.replace('?', np.nan, inplace=True)

# Convert specific columns to numeric (coerce invalid values to NaN)
for col in ['pcv', 'wc', 'rc']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop 'id' column if present (not useful for prediction)
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)


# -------------------- 2. Exploratory Data Analysis (EDA) --------------------

# Plot correlation heatmap for numerical features
plt.figure(figsize=(14, 10))
numeric_only = df.select_dtypes(include=[np.number])

# Heatmap shows relationship between features
sns.heatmap(numeric_only.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Medical Feature Correlation Heatmap")
plt.show()


# -------------------- 3. Preprocessing --------------------

# Separate features (X) and target variable (y)
X = df.drop('classification', axis=1)
y = df['classification']

# Encode target labels (ckd / notckd → 1 / 0)
le_target = LabelEncoder()
y = le_target.fit_transform(y.astype(str))

# Identify numerical and categorical columns
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

# Convert categorical variables to numerical using One-Hot Encoding      yes/no -> 1/0
# drop_first=True avoids dummy variable trap
X = pd.get_dummies(X, columns=cat_cols, drop_first=True)


# -------------------- 4. Train-Test Split --------------------

# Split dataset into training (80%) and testing (20%)
# stratify ensures class distribution remains balanced
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# -------------------- 5. Handling Missing Values --------------------

# Use median strategy to fill missing numerical values   -> SVM,KNN,Logical Regression
num_imputer = SimpleImputer(strategy='median')

# Fit on training data and transform both train and test
X_train[num_cols] = num_imputer.fit_transform(X_train[num_cols])
X_test[num_cols] = num_imputer.transform(X_test[num_cols])


# -------------------- 6. Feature Scaling --------------------

# Standardize features (mean = 0, variance = 1)
scaler = StandardScaler()

# Fit on training data and apply to both sets
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# -------------------- 7. Model Definitions --------------------

# Dictionary of different ML models for comparison
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": CalibratedClassifierCV(
    estimator=SVC(),
    ensemble=False
)
}


# -------------------- 8. Training, Cross-Validation & Evaluation --------------------

results = []  # Store performance results for comparison

# Loop through each model
for name, model in models.items():
    
    print("\n" + "="*50)
    print(f"MODEL: {name}")
    
    # Create pipeline:
    # SMOTE handles class imbalance
    # model performs classification
    pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('model', model)
    ])
    
    # Stratified K-Fold Cross Validation (preserves class ratio)
    cv = StratifiedKFold(n_splits=5)
    
    # Evaluate model using Recall (important for medical problems)
    cv_scores = cross_val_score(pipeline, X_train_scaled, y_train, 
                               cv=cv, scoring='recall')
    
    # Train model on full training data
    pipeline.fit(X_train_scaled, y_train)
    
    # Predict on test data
    y_pred = pipeline.predict(X_test_scaled)
    
    # Predict probabilities for ROC-AUC calculation
    y_proba = pipeline.predict_proba(X_test_scaled)[:, 1]
    
    # Compute ROC-AUC score
    roc = roc_auc_score(y_test, y_proba)
    
    # Print results
    print(f"Mean CV Recall: {cv_scores.mean():.4f}")
    print(f"ROC-AUC: {roc:.4f}")
    print("-"*40)
    
    # Detailed classification metrics
    print(classification_report(y_test, y_pred))
    
    # Store results for later comparison
    results.append({
        "Model": name,
        "CV Recall": cv_scores.mean(),
        "ROC-AUC": roc
    })
    
    # Feature Importance (only for tree-based models)
    if name in ["Random Forest", "Decision Tree", "Gradient Boosting"]:
        
        # Train model separately to extract feature importance
        model.fit(X_train_scaled, y_train)
        
        # Get importance scores for each feature
        importances = pd.Series(model.feature_importances_, index=X.columns)
        
        # Plot top 10 important features
        plt.figure(figsize=(10,6))
        importances.nlargest(10).plot(kind='barh')
        plt.title(f"Top Features - {name}")
        plt.show()
        
    
    


# -------------------- 9. Model Comparison --------------------

# Convert results into DataFrame and sort by ROC-AUC
results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)

print("\nFinal Model Comparison:")
print(results_df)


# -------------------- 10. Confusion Matrix for Best Model --------------------

# Select best model based on highest ROC-AUC
best_model_name = results_df.iloc[0]["Model"]
print(f"\nBest Model: {best_model_name}")

# Recreate pipeline with best model
best_pipeline = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('model', models[best_model_name])
])

# Train best model
best_pipeline.fit(X_train_scaled, y_train)

# Predict using best model
y_pred_best = best_pipeline.predict(X_test_scaled)

# Plot confusion matrix
plt.figure(figsize=(6,5))
sns.heatmap(confusion_matrix(y_test, y_pred_best), annot=True, fmt='d')
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

