import pandas as pd
import numpy as np
import torch

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from imblearn.over_sampling import SMOTE

# ====================================
# LOAD DATA
# ====================================

df = pd.read_csv("data/cleaned_dataset.csv")

print("Dataset Shape:", df.shape)

X = df.drop(columns=["F3924", "F3912"])
y = df["F3924"]

print("Feature Count:", X.shape[1])

# ====================================
# TRAIN TEST SPLIT
# ====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nBefore SMOTE")
print(y_train.value_counts())

# ====================================
# IMPUTE MISSING VALUES
# ====================================

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# ====================================
# SMOTE
# ====================================

smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\nAfter SMOTE")
print(pd.Series(y_train_smote).value_counts())

# ====================================
# COMBINE TRAIN + TEST
# OPTION A
# ====================================

X_all = np.vstack([
    X_train_smote,
    X_test
])

y_all = np.concatenate([
    y_train_smote,
    y_test
])

print("\nCombined Dataset Shape:", X_all.shape)

# ====================================
# SCALE
# ====================================

scaler = StandardScaler()

X_all = scaler.fit_transform(X_all)

# ====================================
# BUILD GRAPH
# ====================================

print("\nBuilding KNN Graph...")

k = 5

knn = NearestNeighbors(
    n_neighbors=k,
    metric="euclidean"
)

knn.fit(X_all)

distances, indices = knn.kneighbors(X_all)

edge_index = []

for i in range(len(X_all)):
    for j in indices[i]:

        if i != j:

            edge_index.append([i, j])
            edge_index.append([j, i])

edge_index = torch.tensor(
    edge_index,
    dtype=torch.long
).t().contiguous()

print("\nGraph Statistics")
print("Nodes:", X_all.shape[0])
print("Edges:", edge_index.shape[1])
print("Features:", X_all.shape[1])

print("\nGraph Built Successfully!")