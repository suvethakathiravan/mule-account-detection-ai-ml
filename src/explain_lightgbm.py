import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from lightgbm import LGBMClassifier

# LOAD DATA

df = pd.read_csv("data/cleaned_dataset.csv")
X = df.drop(columns=["F3924", "F3912"])
y = df["F3924"]

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# HANDLE NaNs

imputer = SimpleImputer(strategy="median")
X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X.columns
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=X.columns
)

# TRAIN LIGHTGBM

model = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=8,
    class_weight="balanced",
    random_state=42
)

print("Training LightGBM...")
model.fit(X_train, y_train)
print("Training Complete!")

# SHAP

print("\nGenerating SHAP Values...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
print("SHAP Complete!")

# GLOBAL FEATURE IMPORTANCE

import numpy as np
# Handle different SHAP output formats
if isinstance(shap_values, list):
    shap_matrix = shap_values[1]
else:
    shap_matrix = shap_values

print("SHAP Shape:", np.array(shap_matrix).shape)

feature_importance = pd.DataFrame({
    "Feature": X_test.columns,
    "Mean_SHAP": np.abs(shap_matrix).mean(axis=0)
})

feature_importance = feature_importance.sort_values(
    by="Mean_SHAP",
    ascending=False
)

print(feature_importance.head(20))

feature_importance = feature_importance.sort_values(
    by="Mean_SHAP",
    ascending=False
)

print("\n===== TOP 20 SHAP FEATURES =====")
print(feature_importance.head(20))

import matplotlib.pyplot as plt

# SHAP BAR PLOT

shap.summary_plot(
    shap_matrix,
    X_test,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.savefig(
    "outputs/shap_bar_plot.png",
    bbox_inches="tight"
)

plt.close()

print("SHAP Bar Plot Saved!")

# SHAP SUMMARY PLOT

shap.summary_plot(
    shap_matrix,
    X_test,
    max_display=20,
    show=False
)

plt.savefig(
    "outputs/shap_summary_plot.png",
    bbox_inches="tight"
)

plt.close()
print("SHAP Summary Plot Saved!")