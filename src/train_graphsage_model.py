import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.over_sampling import SMOTE
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

# =====================================================
# DEVICE
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv("data/cleaned_dataset.csv")
print("Dataset Shape:", df.shape)

X_raw = df.drop(columns=["F3924", "F3912"])
y     = df["F3924"].values

print("Feature Count:", X_raw.shape[1])

# =====================================================
# IMPUTATION + SCALING
# =====================================================

imputer  = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X_raw)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# =====================================================
# TRAIN / VALIDATION / TEST SPLIT
# Split first — SMOTE applied only on training data
# =====================================================

all_indices = np.arange(len(y))

train_val_idx, test_idx = train_test_split(
    all_indices,
    test_size=0.2,
    random_state=42,
    stratify=y
)

train_idx, val_idx = train_test_split(
    train_val_idx,
    test_size=0.25,
    random_state=42,
    stratify=y[train_val_idx]
)

print(f"\nSplit Summary (before SMOTE):")
print(f"  Train : {len(train_idx):,} ({y[train_idx].sum()} mules)")
print(f"  Val   : {len(val_idx):,} ({y[val_idx].sum()} mules)")
print(f"  Test  : {len(test_idx):,} ({y[test_idx].sum()} mules)")

# =====================================================
# SMOTE — only on training data
# Never apply SMOTE before splitting
# Never apply SMOTE on val or test sets
# =====================================================

print("\nApplying SMOTE on training data only...")

smote = SMOTE(random_state=42, k_neighbors=5)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_scaled[train_idx],
    y[train_idx]
)

print(f"Before SMOTE — Mules: {y[train_idx].sum()} / {len(train_idx)}")
print(f"After  SMOTE — Mules: {y_train_resampled.sum()} / {len(X_train_resampled)}")

# =====================================================
# COMBINE: SMOTE train + original val + original test
# =====================================================

X_val  = X_scaled[val_idx]
X_test = X_scaled[test_idx]
y_val  = y[val_idx]
y_test = y[test_idx]

X_combined = np.vstack([X_train_resampled, X_val, X_test])
y_combined = np.concatenate([y_train_resampled, y_val, y_test])

n_train = len(X_train_resampled)
n_val   = len(X_val)
n_test  = len(X_test)
n_total = len(X_combined)

print(f"\nCombined Dataset Size: {n_total:,}")
print(f"  Train (with SMOTE) : {n_train:,}")
print(f"  Val                : {n_val:,}")
print(f"  Test               : {n_test:,}")

# =====================================================
# BUILD KNN GRAPH
# Built on SMOTE-augmented training nodes
# Val/Test nodes connect to training nodes only
# =====================================================

print("\nBuilding Graph...")

k   = 5
knn = NearestNeighbors(n_neighbors=k, metric="euclidean")
knn.fit(X_train_resampled)

distances, indices = knn.kneighbors(X_combined)

edge_index = []
for global_i in range(n_total):
    for local_j in indices[global_i]:
        global_j = local_j  # train nodes are at indices 0..n_train-1
        if global_i != global_j:
            edge_index.append([global_i, global_j])
            edge_index.append([global_j, global_i])

edge_index = list(set(map(tuple, edge_index)))
edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

print(f"Edges: {edge_index.shape[1]}")

# =====================================================
# MASKS
# =====================================================

train_mask = torch.zeros(n_total, dtype=torch.bool)
val_mask   = torch.zeros(n_total, dtype=torch.bool)
test_mask  = torch.zeros(n_total, dtype=torch.bool)

train_mask[:n_train]                    = True
val_mask[n_train:n_train + n_val]       = True
test_mask[n_train + n_val:]             = True

# =====================================================
# DATA OBJECT
# =====================================================

data = Data(
    x          = torch.tensor(X_combined, dtype=torch.float),
    edge_index = edge_index,
    y          = torch.tensor(y_combined, dtype=torch.long)
)

data.train_mask = train_mask
data.val_mask   = val_mask
data.test_mask  = test_mask
data            = data.to(device)

print("\nGraph Statistics")
print("  Nodes    :", data.num_nodes)
print("  Edges    :", data.num_edges)
print("  Features :", data.num_node_features)

# =====================================================
# CLASS WEIGHTS
# After SMOTE the classes are balanced in training
# Use mild weighting as a safety net
# =====================================================

num_neg = (y_train_resampled == 0).sum()
num_pos = (y_train_resampled == 1).sum()
weight  = num_neg / num_pos

class_weights = torch.tensor(
    [1.0, float(weight)],
    dtype=torch.float
).to(device)

print(f"\nClass Weight after SMOTE: {weight:.4f}")

# =====================================================
# GRAPHSAGE MODEL
# Dropout + reduced hidden size to prevent overfitting
# =====================================================

class GraphSAGE(torch.nn.Module):

    def __init__(self, in_channels, hidden1=64, hidden2=32, dropout=0.5):
        super().__init__()

        self.conv1   = SAGEConv(in_channels, hidden1)
        self.conv2   = SAGEConv(hidden1, hidden2)
        self.conv3   = SAGEConv(hidden2, 2)
        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, x, edge_index):

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv3(x, edge_index)

        return x


model = GraphSAGE(
    in_channels = data.num_node_features,
    hidden1     = 64,
    hidden2     = 32,
    dropout     = 0.5
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr           = 0.005,
    weight_decay = 1e-3
)

criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

# =====================================================
# TRAINING WITH EARLY STOPPING
# =====================================================

print("\nTraining GraphSAGE with SMOTE...\n")

best_val_f1      = 0.0
best_epoch       = 0
patience         = 20
patience_count   = 0
best_model_state = None

for epoch in range(1, 301):

    # --- Train ---
    model.train()
    optimizer.zero_grad()
    out  = model(data.x, data.edge_index)
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

    # --- Validate ---
    model.eval()
    with torch.no_grad():
        val_out     = model(data.x, data.edge_index)
        val_pred    = val_out.argmax(dim=1)
        val_true_np = data.y[data.val_mask].cpu().numpy()
        val_pred_np = val_pred[data.val_mask].cpu().numpy()

        val_f1     = f1_score(val_true_np, val_pred_np, zero_division=0)
        val_recall = recall_score(val_true_np, val_pred_np, zero_division=0)
        val_prec   = precision_score(val_true_np, val_pred_np, zero_division=0)

    if epoch % 10 == 0:
        print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | "
              f"Val Precision: {val_prec:.4f} | "
              f"Val Recall: {val_recall:.4f} | "
              f"Val F1: {val_f1:.4f}")

    # --- Early stopping ---
    if val_f1 > best_val_f1:
        best_val_f1      = val_f1
        best_epoch       = epoch
        patience_count   = 0
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        patience_count += 1

    if patience_count >= patience:
        print(f"\nEarly stopping triggered at epoch {epoch}")
        print(f"Best epoch : {best_epoch} | Best Val F1: {best_val_f1:.4f}")
        break

model.load_state_dict(best_model_state)
print(f"\nTraining Complete! Loaded best model from epoch {best_epoch}")

# =====================================================
# TRAINING SET PERFORMANCE (overfitting check)
# =====================================================

model.eval()
with torch.no_grad():
    out  = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)

train_true = data.y[data.train_mask].cpu().numpy()
train_pred = pred[data.train_mask].cpu().numpy()

print("\n===== TRAINING RESULTS (overfitting check) =====")
print(classification_report(train_true, train_pred, zero_division=0))

# =====================================================
# TEST SET EVALUATION
# =====================================================

y_true = data.y[data.test_mask].cpu().numpy()
y_pred = pred[data.test_mask].cpu().numpy()

print("===== TEST RESULTS =====")
print(classification_report(y_true, y_pred, zero_division=0))

print("===== CONFUSION MATRIX =====")
cm = confusion_matrix(y_true, y_pred)
print(cm)
tn, fp, fn, tp = cm.ravel()
print(f"\n  True Positives  (Mules caught)  : {tp}")
print(f"  False Negatives (Mules missed)  : {fn}")
print(f"  False Positives (Wrong flags)   : {fp}")
print(f"  True Negatives  (Legit correct) : {tn}")

print("\n===== METRICS =====")
test_precision = precision_score(y_true, y_pred, zero_division=0)
test_recall    = recall_score(y_true, y_pred, zero_division=0)
test_f1        = f1_score(y_true, y_pred, zero_division=0)
test_acc       = accuracy_score(y_true, y_pred)

print(f"Accuracy  : {test_acc:.4f}")
print(f"Precision : {test_precision:.4f}")
print(f"Recall    : {test_recall:.4f}")
print(f"F1        : {test_f1:.4f}")

# =====================================================
# OVERFITTING SUMMARY
# =====================================================

train_f1 = f1_score(train_true, train_pred, zero_division=0)
gap      = train_f1 - test_f1

print("\n===== OVERFITTING CHECK =====")
print(f"Train F1 : {train_f1:.4f}")
print(f"Test  F1 : {test_f1:.4f}")
print(f"Gap      : {gap:.4f}", end="  ")

if gap < 0.10:
    print("✅ Good generalisation")
elif gap < 0.20:
    print("⚠️  Mild overfitting")
else:
    print("❌ Significant overfitting")

# =====================================================
# SMOTE IMPACT SUMMARY
# =====================================================

print("\n===== SMOTE IMPACT SUMMARY =====")
print(f"Training mules before SMOTE : {y[train_idx].sum()}")
print(f"Training mules after  SMOTE : {y_train_resampled.sum()}")
print(f"Test mules detected         : {tp} / {tp + fn}")
print(f"False positives             : {fp}")
print(f"Final F1                    : {test_f1:.4f}")