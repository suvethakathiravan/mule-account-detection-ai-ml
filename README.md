# Mule Account Detection using AI/ML

## Project Overview
This project develops machine learning and graph-based approaches for detecting suspicious mule accounts in financial transactions.

The study evaluates multiple techniques including:

- LightGBM
- XGBoost
- Isolation Forest
- PCA + Isolation Forest
- Autoencoders
- PCA Autoencoders
- Graph Neural Networks (GraphSAGE)
- SMOTE
- Balanced Bagging
- SHAP Explainable AI

---

## Dataset

- Total Records: 9,082
- Features: 2,908
- Highly Imbalanced Dataset

---

## Models Evaluated

| Model | Precision | Recall | F1 Score |
|-------|-----------|--------|----------|
| LightGBM | 100% | 81.25% | 89.7% |
| XGBoost | 93.8% | 93.8% | 93.8% |
| GraphSAGE | 50% | 62.5% | 55.6% |
| Balanced Bagging | 25.9% | 87.5% | 40.0% |
| Autoencoder | 2.2% | 12.5% | 3.7% |
| Isolation Forest | 0% | 0% | 0% |

---

## Key Findings

- Supervised tree-based models performed best.
- Anomaly detection methods failed to identify mule accounts.
- SMOTE did not improve model performance.
- Balanced Bagging improved recall but significantly reduced precision.
- SHAP analysis improved model explainability.

---

## Technologies Used

- Python
- Scikit-Learn
- LightGBM
- XGBoost
- PyTorch Geometric
- TensorFlow/Keras
- SHAP
- Pandas
- NumPy
- Matplotlib

---

## Explainable AI

SHAP analysis identified the following as the most influential features:

- F3898
- F3914
- F270
- F3908
- F2489

---

## Author

Suvetha Kathiravan
B.Tech Data Analytics
SRM Institute of Science and Technology