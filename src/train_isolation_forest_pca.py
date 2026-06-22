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

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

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

print("Original Feature Count:", X.shape[1])

# =========================
# Train Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# Impute Missing Values
# =========================

imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# =========================
# Scale Data
# =========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# =========================
# PCA
# =========================

pca = PCA(
    n_components=50,
    random_state=42
)

X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print("PCA Feature Count:", X_train_pca.shape[1])

# =========================
# Train on Normal Accounts
# =========================

X_train_normal = X_train_pca[y_train == 0]

# =========================
# Isolation Forest
# =========================

model = IsolationForest(
    contamination=0.01,
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

print("\nTraining PCA + Isolation Forest...")

model.fit(X_train_normal)

print("Training Complete!")

# =========================
# Predict
# =========================

y_pred = model.predict(X_test_pca)

# -1 anomaly -> mule
#  1 normal -> legitimate

y_pred = [1 if x == -1 else 0 for x in y_pred]

# =========================
# Evaluation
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