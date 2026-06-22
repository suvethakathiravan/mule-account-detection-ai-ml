import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping

# =========================
# Load Data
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
# Train ONLY on legitimate accounts
# =========================

X_train_normal = X_train[y_train == 0]

# =========================
# Impute Missing Values
# =========================

imputer = SimpleImputer(strategy="median")

X_train_normal = imputer.fit_transform(X_train_normal)
X_test = imputer.transform(X_test)

# =========================
# Scale
# =========================

scaler = StandardScaler()

X_train_normal = scaler.fit_transform(X_train_normal)
X_test = scaler.transform(X_test)

# =========================
# Autoencoder Architecture
# =========================

input_dim = X_train_normal.shape[1]

input_layer = Input(shape=(input_dim,))

encoded = Dense(128, activation="relu")(input_layer)
encoded = Dense(64, activation="relu")(encoded)

decoded = Dense(128, activation="relu")(encoded)
decoded = Dense(input_dim, activation="linear")(decoded)

autoencoder = Model(input_layer, decoded)

autoencoder.compile(
    optimizer="adam",
    loss="mse"
)

autoencoder.summary()

# =========================
# Train
# =========================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = autoencoder.fit(
    X_train_normal,
    X_train_normal,
    epochs=30,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# =========================
# Reconstruction Error
# =========================

reconstructed = autoencoder.predict(X_test)

mse = np.mean(
    np.square(X_test - reconstructed),
    axis=1
)
print("\nReconstruction Error Statistics")
print("Min :", mse.min())
print("Max :", mse.max())
print("Mean:", mse.mean())

print("\nPercentiles")
for p in [90, 95, 97, 98, 99]:
    print(f"{p}%:", np.percentile(mse, p))
# =========================
# Threshold
# =========================

thresholds = [90, 95, 97, 98, 99]

for p in thresholds:

    threshold = np.percentile(mse, p)

    y_pred = (mse > threshold).astype(int)

    print(f"\n===== Threshold {p}% =====")

    print(
        "Precision:",
        round(
            precision_score(
                y_test,
                y_pred,
                zero_division=0
            ),
            4
        )
    )

    print(
        "Recall:",
        round(
            recall_score(
                y_test,
                y_pred,
                zero_division=0
            ),
            4
        )
    )

    print(
        "F1:",
        round(
            f1_score(
                y_test,
                y_pred,
                zero_division=0
            ),
            
        )
    )

# =========================
# Evaluation
# =========================

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))

print("\n===== METRICS =====")

print(
    "Accuracy:",
    round(accuracy_score(y_test, y_pred), 4)
)

print(
    "Precision:",
    round(precision_score(y_test, y_pred, zero_division=0), 4)
)

print(
    "Recall:",
    round(recall_score(y_test, y_pred, zero_division=0), 4)
)

print(
    "F1:",
    round(f1_score(y_test, y_pred, zero_division=0), 4)
)