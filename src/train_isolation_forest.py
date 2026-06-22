import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.ensemble import IsolationForest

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

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# =========================
# Isolation Forest
# =========================

model = IsolationForest(
    contamination=0.01,     # Expected anomaly percentage
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Isolation Forest...")

model.fit(X_train)

print("Training Complete!")

# =========================
# Predictions
# =========================

y_pred = model.predict(X_test)

# Isolation Forest Output:
# -1 = anomaly
#  1 = normal

y_pred = [1 if x == -1 else 0 for x in y_pred]

# =========================
# Evaluation
# =========================

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))

print("\n===== METRICS =====")

print("Accuracy :",
      round(accuracy_score(y_test, y_pred), 4))

print("Precision:",
      round(precision_score(y_test, y_pred, zero_division=0), 4))

print("Recall   :",
      round(recall_score(y_test, y_pred, zero_division=0), 4))

print("F1 Score :",
      round(f1_score(y_test, y_pred, zero_division=0), 4))