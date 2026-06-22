import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier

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

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=X_test.columns
)

# =========================
# SMOTE
# =========================

print("\nBefore SMOTE:")
print(y_train.value_counts())

smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_train, y_train = smote.fit_resample(
    X_train,
    y_train
)

print("\nAfter SMOTE:")
print(pd.Series(y_train).value_counts())

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# =========================
# LightGBM Model
# =========================

model = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=8,
    class_weight="balanced",
    random_state=42
)

print("\nTraining LightGBM with SMOTE...")

model.fit(X_train, y_train)

print("Training Complete!")

# =========================
# Default Predictions
# =========================

y_pred = model.predict(X_test)

# =========================
# Probability Predictions
# =========================

y_prob = model.predict_proba(X_test)[:, 1]

# =========================
# Evaluation
# =========================

print("\n===== DEFAULT MODEL RESULTS =====")

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# =========================
# Threshold Tuning
# =========================

print("\n===== THRESHOLD TESTING =====")

thresholds = [0.5, 0.4, 0.3, 0.2, 0.1]

for threshold in thresholds:

    y_pred_thresh = (y_prob >= threshold).astype(int)

    precision = precision_score(
        y_test,
        y_pred_thresh,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred_thresh,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred_thresh,
        zero_division=0
    )

    print(f"\nThreshold = {threshold}")
    print(f"Precision = {precision:.3f}")
    print(f"Recall    = {recall:.3f}")
    print(f"F1 Score  = {f1:.3f}")

# =========================
# Feature Importance
# =========================

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== TOP 20 FEATURES =====")
print(feature_importance.head(20))