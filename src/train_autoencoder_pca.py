import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

from sklearn.metrics import (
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

print("Original Features:", X.shape[1])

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
# Train ONLY on Legitimate Accounts
# =========================

X_train_normal = X_train[y_train == 0]

# =========================
# Missing Value Imputation
# =========================

imputer = SimpleImputer(strategy="median")

X_train_normal = imputer.fit_transform(X_train_normal)
X_test = imputer.transform(X_test)

# =========================
# Scaling
# =========================

scaler = StandardScaler()

X_train_normal = scaler.fit_transform(X_train_normal)
X_test = scaler.transform(X_test)

# =========================
# PCA
# =========================

pca = PCA(
    n_components=50,
    random_state=42
)

X_train_normal = pca.fit_transform(X_train_normal)
X_test = pca.transform(X_test)

print("PCA Features:", X_train_normal.shape[1])

# =========================
# Autoencoder
# =========================

input_dim = X_train_normal.shape[1]

input_layer = Input(shape=(input_dim,))

encoded = Dense(32, activation="relu")(input_layer)
encoded = Dense(16, activation="relu")(encoded)

decoded = Dense(32, activation="relu")(encoded)
decoded = Dense(input_dim, activation="linear")(decoded)

autoencoder = Model(
    inputs=input_layer,
    outputs=decoded
)

autoencoder.compile(
    optimizer="adam",
    loss="mse"
)

# =========================
# Training
# =========================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

print("\nTraining PCA Autoencoder...")

autoencoder.fit(
    X_train_normal,
    X_train_normal,
    epochs=30,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

print("Training Complete!")

# =========================
# Reconstruction Error
# =========================

reconstructed = autoencoder.predict(X_test)

mse = np.mean(
    np.square(X_test - reconstructed),
    axis=1
)

# =========================
# Threshold Sweep
# =========================

print("\n===== THRESHOLD TESTING =====")

for p in [90, 95, 97, 98, 99]:

    threshold = np.percentile(mse, p)

    y_pred = (mse > threshold).astype(int)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    print(f"\nThreshold {p}%")
    print(f"Precision = {precision:.4f}")
    print(f"Recall    = {recall:.4f}")
    print(f"F1 Score  = {f1:.4f}")