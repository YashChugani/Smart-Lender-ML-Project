# explain_model.py
# Model Explainability with SHAP

import pandas as pd
import numpy as np
import shap
import pickle
import os
import matplotlib.pyplot as plt
from train_model_advanced import preprocess_data  # reuse preprocessing

# -----------------------------
# Load Model + Scaler
# -----------------------------
model_path = "model/final_model_advanced.pkl"
scaler_path = "model/scaler_advanced.pkl"

with open(model_path, "rb") as f:
    best_model = pickle.load(f)

with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

print("***** Loaded trained model and scaler. *****")

# -----------------------------
# Prepare Data
# -----------------------------
data = pd.read_csv("data/loan_prediction.csv")
X, y, _ = preprocess_data(data)

# -----------------------------
# SHAP Explainability
# -----------------------------
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X)

# -----------------------------
# Create output folder
# -----------------------------
os.makedirs("explainability", exist_ok=True)

# -----------------------------
# Global Explainability
# -----------------------------
print("***** Saving global feature importance (bar + beeswarm) *****")

# Bar chart (mean importance)
shap.summary_plot(shap_values, X, plot_type="bar", show=False)
plt.savefig("explainability/global_importance.png", bbox_inches="tight")
plt.close()

# Beeswarm (distribution of effects)
shap.summary_plot(shap_values, X, show=False)
plt.savefig("explainability/global_beeswarm.png", bbox_inches="tight")
plt.close()

# ------------------------------------------------------
# Per-Instance Explainability (Random 5 Borrowers)
# ------------------------------------------------------

borrower_indices = np.random.choice(X.index, 5, replace=False)

for borrower_idx in borrower_indices:
    # Get prediction and actual outcome
    proba = best_model.predict_proba([X.iloc[borrower_idx].values])[0][1]
    pred_label = 1 if proba >= 0.5 else 0
    actual_label = y.iloc[borrower_idx]

    status = "approved" if pred_label == 1 else "denied"
    fname_prefix = f"borrower_{borrower_idx}_{status}_p{proba:.2f}_actual{actual_label}"

    print(f"***** Saving plots for {fname_prefix} *****")

    # Waterfall plot (wrapped in new figure to save properly)
    plt.figure()
    shap.plots._waterfall.waterfall_legacy(
        explainer.expected_value,
        shap_values[borrower_idx],
        feature_names=list(X.columns),
        features=X.iloc[borrower_idx].values
    )
    plt.savefig(f"explainability/{fname_prefix}_waterfall.png", bbox_inches="tight")
    plt.close()

    # Decision plot
    plt.figure()
    shap.decision_plot(
        explainer.expected_value,
        shap_values[borrower_idx],
        feature_names=list(X.columns),
        features=X.iloc[borrower_idx].values,
        show=False
    )
    plt.savefig(f"explainability/{fname_prefix}_decision.png", bbox_inches="tight")
    plt.close()