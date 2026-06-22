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

X = df.drop(columns=["F3924", "F3912"])
y = df["F3924"]

# =========================
# Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# Train ONLY on Normal Accounts
# =========================

X_train_normal = X_train[y_train == 0]

print("Normal Training Samples:",
      X_train_normal.shape)

model = IsolationForest(
    contamination=0.05,
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Isolation Forest...")

model.fit(X_train_normal)

print("Training Complete!")

# =========================
# Predict
# =========================

y_pred = model.predict(X_test)

y_pred = [1 if x == -1 else 0 for x in y_pred]

# =========================
# Evaluate
# =========================

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nAccuracy:",
      round(accuracy_score(y_test, y_pred), 4))

print("Precision:",
      round(precision_score(y_test, y_pred, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_test, y_pred, zero_division=0), 4))

print("F1:",
      round(f1_score(y_test, y_pred, zero_division=0), 4))