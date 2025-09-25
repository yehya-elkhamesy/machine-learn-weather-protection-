# Import necessary libraries
import os #file handling
import pandas as pd #data manipulation
import numpy as np #numerical operations
import matplotlib.pyplot as plt # graphs
import joblib #save and load models

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

# ------------------------------
# Part I: Data Preparation
# ------------------------------

# Load dataset
file_path = r"D:\college pdfs\2nd year\2nd term\Machine Learning\project\weatherAUS_train.csv"
df = pd.read_csv(file_path)

# Overview
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Visualize target distribution
rain_counts = df['RainTomorrow'].value_counts()
plt.bar(rain_counts.index.astype(str), rain_counts.values)
plt.title('Target Distribution: Rain Tomorrow')
plt.xlabel('Rain Tomorrow')
plt.ylabel('Count')
plt.show()

# Preprocessing
df = df.dropna()  # Drop missing values

label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Split features and target
X = df.drop('RainTomorrow', axis=1)
y = df['RainTomorrow']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# Part II: Train Models
# ------------------------------

# Logistic Regression
log_model = LogisticRegression(max_iter=200)
log_model.fit(X_train_scaled, y_train)

# SVM
svm_model = SVC(kernel='rbf', C=1.0, gamma='scale')
svm_model.fit(X_train_scaled, y_train)

# Decision Tree (no scaling needed)
tree_model = DecisionTreeClassifier(max_depth=5)
tree_model.fit(X_train, y_train)

# ------------------------------
# Neural Network (MLPClassifier)
# ------------------------------

model_file = "best_sklearn_nn.pkl"
if os.path.exists(model_file):
    print("\nLoading saved neural network model...")
    nn_model = joblib.load(model_file)
else:
    print("\nTraining new neural network model...")

    nn_model = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation='relu',
        solver='adam',
        max_iter=200,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.2,
        verbose=True
    )

    nn_model.fit(X_train_scaled, y_train)
    joblib.dump(nn_model, model_file)

# ------------------------------
# Evaluation Function
# ------------------------------

def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    print(f"\n=== {name} Evaluation ===")
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    print("Train Accuracy:", accuracy_score(y_train, train_preds))
    print("Test Accuracy:", accuracy_score(y_test, test_preds))
    print("Classification Report:\n", classification_report(y_test, test_preds))
    print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds))

# ------------------------------
# Run All Evaluations
# ------------------------------

evaluate_model("Logistic Regression", log_model, X_train_scaled, y_train, X_test_scaled, y_test)
evaluate_model("Neural Network", nn_model, X_train_scaled, y_train, X_test_scaled, y_test)
evaluate_model("SVM", svm_model, X_train_scaled, y_train, X_test_scaled, y_test)
evaluate_model("Decision Tree", tree_model, X_train, y_train, X_test, y_test)

# ------------------------------
# Accuracy Summary
# ------------------------------

results = {
    "Logistic Regression": accuracy_score(y_test, log_model.predict(X_test_scaled)),
    "Neural Network": accuracy_score(y_test, nn_model.predict(X_test_scaled)),
    "SVM": accuracy_score(y_test, svm_model.predict(X_test_scaled)),
    "Decision Tree": accuracy_score(y_test, tree_model.predict(X_test))
}

print("\n=== Accuracy Summary ===")
for model_name, acc in results.items():
    print(f"{model_name}: {acc:.4f}")

# Plot accuracy summary
plt.figure(figsize=(8, 5))
plt.bar(results.keys(), results.values(), color='skyblue')
plt.ylabel('Test Accuracy')
plt.title('Model Comparison - Test Accuracy')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
