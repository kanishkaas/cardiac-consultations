import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
import os
import pickle

from sklearn.utils import resample
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings('ignore')
sns.set_style("whitegrid", {'axes.grid': False})

# Load and preprocess dataset
dataset = pd.read_csv('processed.cleveland.csv')
dataset = dataset.dropna()

# Remove outliers using IQR
Q1 = dataset.quantile(0.25)
Q3 = dataset.quantile(0.75)
IQR = Q3 - Q1
dataset = dataset[~((dataset < (Q1 - 1.5 * IQR)) | (dataset > (Q3 + 1.5 * IQR))).any(axis=1)]

# Balance the dataset using upsampling
dataset["target"] = dataset["target"].apply(lambda x: 1 if x > 0 else 0)
healthy = dataset[dataset.target == 0]
diseased = dataset[dataset.target == 1]
diseased_upsampled = resample(diseased, replace=True, n_samples=len(healthy), random_state=42)
balanced_data = pd.concat([healthy, diseased_upsampled])

# Train-test split
X = balanced_data.drop("target", axis=1)
y = balanced_data["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define and tune Random Forest model
rf = RandomForestClassifier(random_state=42)
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'max_features': ['sqrt', 'log2'],
    'criterion': ['gini', 'entropy']
}
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print(f"\n Best Parameters: {grid_search.best_params_}")
print(f" Best Cross-Validation Accuracy: {grid_search.best_score_ * 100:.2f}%")

# Evaluation on test set
y_pred = best_model.predict(X_test)
y_probs = best_model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
print(f"\n Test Accuracy: {acc * 100:.2f}%")
print("\n Classification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
roc_auc_score = auc(fpr, tpr)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc_score:.2f})", color='darkorange')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic (ROC) Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

print(f" AUC Score: {roc_auc_score * 100:.2f}%")

# Save model
os.makedirs('models', exist_ok=True)
with open('models/final_random_forest_model.pkl', 'wb') as file:
    pickle.dump(best_model, file)
print("\n💾 Model saved as 'models/final_random_forest_model.pkl'")
