import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

from imblearn.ensemble import BalancedBaggingClassifier

# =========================
# Load Dataset
# =========================

df = pd.read_csv("data/cleaned_dataset.csv")

print("Dataset Shape:", df.shape)

# =========================
# Features and Target
# =========================

X = df.drop(columns=["F3924", "F3912"])
y = df["F3924"]

print("X Shape:", X.shape)
print("y Shape:", y.shape)

# =========================
# Train-Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# Handle Missing Values
# =========================

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# =========================
# Balanced Bagging
# =========================

model = BalancedBaggingClassifier(
    estimator=DecisionTreeClassifier(
        max_depth=8,
        random_state=42
    ),
    n_estimators=50,
    sampling_strategy="auto",
    replacement=False,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Balanced Bagging...")

model.fit(X_train, y_train)

print("Training Complete!")

# =========================
# Predictions
# =========================

y_pred = model.predict(X_test)

# =========================
# Results
# =========================

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))

print("\n===== METRICS =====")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, y_pred, zero_division=0), 4))
print("F1       :", round(f1_score(y_test, y_pred, zero_division=0), 4))