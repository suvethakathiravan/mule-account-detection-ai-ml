import pandas as pd
import numpy as np
import torch

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split

from torch_geometric.data import Data

# =========================
# Load Dataset
# =========================

df = pd.read_csv("data/cleaned_dataset.csv")

print("Dataset Shape:", df.shape)

# =========================
# Features + Target
# =========================

X = df.drop(columns=["F3924", "F3912"])
y = df["F3924"]

print("Feature Count:", X.shape[1])

# =========================
# Missing Values
# =========================

imputer = SimpleImputer(strategy="median")

X = imputer.fit_transform(X)

# =========================
# Scaling
# =========================

scaler = StandardScaler()

X = scaler.fit_transform(X)

# =========================
# Build KNN Graph
# =========================

print("\nBuilding KNN Graph...")

k = 5

knn = NearestNeighbors(
    n_neighbors=k + 1,
    metric="euclidean"
)

knn.fit(X)

distances, indices = knn.kneighbors(X)

# =========================
# Edge List
# =========================

edge_index = []

for i in range(len(indices)):
    for j in indices[i][1:]:
        edge_index.append([i, j])

edge_index = torch.tensor(
    edge_index,
    dtype=torch.long
).t().contiguous()

# =========================
# PyG Data Object
# =========================

x = torch.tensor(
    X,
    dtype=torch.float
)

y = torch.tensor(
    y.values,
    dtype=torch.long
)

data = Data(
    x=x,
    edge_index=edge_index,
    y=y
)

print("\nGraph Statistics")
print("Nodes:", data.num_nodes)
print("Edges:", data.num_edges)
print("Features:", data.num_node_features)

print("\nGraph Built Successfully!")