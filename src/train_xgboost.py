import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier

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
# Class Weight
# =========================

scale_pos_weight = 9001 / 81

print("Scale Pos Weight:", scale_pos_weight)

# =========================
# XGBoost Model
# =========================

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric="logloss"
)

print("\nTraining XGBoost...")

model.fit(X_train, y_train)

print("Training Complete!")

# Predictions

y_pred = model.predict(X_test)

# Get probability scores
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# Threshold Testing

from sklearn.metrics import precision_score, recall_score, f1_score

print("\n===== THRESHOLD TESTING =====")

for threshold in [0.5, 0.4, 0.3, 0.2, 0.1]:

    y_pred_thresh = (y_prob >= threshold).astype(int)

    print(f"\nThreshold = {threshold}")

    print(
        f"Precision = {precision_score(y_test, y_pred_thresh):.3f}"
    )

    print(
        f"Recall = {recall_score(y_test, y_pred_thresh):.3f}"
    )

    print(
        f"F1 Score = {f1_score(y_test, y_pred_thresh):.3f}"
    )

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

print("\nTop 20 Important Features")
print(feature_importance.head(20))