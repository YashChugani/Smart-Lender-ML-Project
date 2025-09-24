# train_model_advanced.py
# Advanced modeling for Smart Lender - XGBoost / LightGBM / CatBoost + ensemble
# Saves model -> model/final_model_advanced.pkl
# Saves scaler -> model/scaler_advanced.pkl

import os
import pickle
import pandas as pd
import numpy as np
from imblearn.combine import SMOTETomek
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.ensemble import VotingClassifier

# Try/except imports for the boosting libraries (in requirements add them)
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None

import warnings
import sys

# Suppress repetitive warnings (XGBoost/LightGBM)
warnings.filterwarnings("ignore", category=UserWarning)

# Setup training logs folder
log_dir = os.path.join("training_logs")
os.makedirs(log_dir, exist_ok=True)

# Redirect stdout to file (all print logs)
log_path = os.path.join(log_dir, "training_log.txt")
sys.stdout = open(log_path, "w")


RANDOM_STATE = 42


# ---------------------
# DATA PRE-PROCESSING
# ---------------------
def preprocess_data(df):
    """
    Returns: X_resampled (DataFrame), y_resampled (Series), scaler (fitted)
    """
    df = df.copy()

    # Remove irrelevant column if present
    if 'Loan_ID' in df.columns:
        df = df.drop('Loan_ID', axis=1)

    # Normalize column names (in case)
    df.columns = [c.strip() for c in df.columns]

    
    # Use mode/median where appropriate, with safe guards if column missing
    if 'Gender' in df.columns:
        df['Gender'] = df['Gender'].fillna(df['Gender'].mode().iloc[0] if not df['Gender'].mode().empty else 'Male')
    if 'Married' in df.columns:
        df['Married'] = df['Married'].fillna(df['Married'].mode().iloc[0] if not df['Married'].mode().empty else 'No')
    if 'Self_Employed' in df.columns:
        df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode().iloc[0] if not df['Self_Employed'].mode().empty else 'No')
    if 'LoanAmount' in df.columns:
        df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
    if 'Loan_Amount_Term' in df.columns:
        df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode().iloc[0] if not df['Loan_Amount_Term'].mode().empty else 360)
    if 'Credit_History' in df.columns:
        df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode().iloc[0] if not df['Credit_History'].mode().empty else 1)

    
    if 'Dependents' in df.columns:
        df['Dependents'] = df['Dependents'].astype(str).str.replace('+', '', regex=False)
        # if still non-numeric entries exist, fill with mode
        df['Dependents'] = df['Dependents'].replace('nan', np.nan)
        df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode().iloc[0] if not df['Dependents'].mode().empty else '0')

    # Encoding categorical variables
    le = LabelEncoder()

    # Binary columns (if present)
    binary_cols = [c for c in ['Gender', 'Married', 'Self_Employed'] if c in df.columns]
    for col in binary_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # One-hot for multi-class columns present in original
    for col in ['Education', 'Property_Area']:
        if col in df.columns:
            df = pd.get_dummies(df, columns=[col], drop_first=True)

    # Target encoding (Loan_Status)
    if 'Loan_Status' in df.columns:
        df['Loan_Status'] = le.fit_transform(df['Loan_Status'].astype(str))

    # Final feature/target split
    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status']

    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

    # Balance dataset using SMOTETomek
    smk = SMOTETomek(random_state=RANDOM_STATE)
    X_resampled, y_resampled = smk.fit_resample(X_scaled, y)
    X_resampled = pd.DataFrame(X_resampled, columns=X.columns)
    y_resampled = pd.Series(y_resampled, name='Loan_Status')

    return X_resampled, y_resampled, scaler


# --------------------------------
# HYPERPARAMETER TUNING + TRAINING
# --------------------------------
def train_models(X_train, X_test, y_train, y_test, scaler):
    """
    Trains several models with RandomizedSearchCV where possible.
    Returns list of result dicts for each model.
    """
    models = {}

    # XGBoost
    if XGBClassifier is not None:
        xgb_base = XGBClassifier(eval_metric='logloss', random_state=RANDOM_STATE)
        xgb_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 4, 6, 8],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.7, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0]
        }
        models['XGBoost'] = {'model': xgb_base, 'params': xgb_params}

    # LightGBM
    if LGBMClassifier is not None:
        lgbm_base = LGBMClassifier(random_state=RANDOM_STATE)
        lgbm_params = {
            'n_estimators': [100, 200, 300],
            'num_leaves': [31, 50, 70],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.7, 0.8, 1.0]
        }
        models['LightGBM'] = {'model': lgbm_base, 'params': lgbm_params}

    # CatBoost
    if CatBoostClassifier is not None:
        cat_base = CatBoostClassifier(verbose=0, random_state=RANDOM_STATE)
        cat_params = {
            'iterations': [100, 200, 300],
            'depth': [4, 6, 8],
            'learning_rate': [0.01, 0.05, 0.1],
            'l2_leaf_reg': [1, 3, 5]
        }
        models['CatBoost'] = {'model': cat_base, 'params': cat_params}

    results = []

    for name, cfg in models.items():
        print(f"\nTraining {name} (with RandomizedSearchCV)...")
        rs = RandomizedSearchCV(
            estimator=cfg['model'],
            param_distributions=cfg['params'],
            n_iter=20,
            scoring='f1',     # keep f1 for tuning balance between precision & recall
            cv=5,
            random_state=RANDOM_STATE,
            verbose=1,
            n_jobs=-1
        )

        rs.fit(X_train, y_train)
        best_model = rs.best_estimator_

        # Predictions + probabilities
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan
        cv_auc_scores = cross_val_score(best_model, X_train, y_train, cv=StratifiedKFold(5), scoring='roc_auc', n_jobs=-1)

        print(f"\nModel: {name}")
        print(f"Best Params: {rs.best_params_}")
        print(f"Test Accuracy: {acc:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall: {rec:.4f}")
        if not np.isnan(auc):
            print(f"AUC: {auc:.4f}")
        print(f"Cross-Validation ROC AUC Mean: {cv_auc_scores.mean():.4f}")
        print(f"Cross-Validation ROC AUC Std: {cv_auc_scores.std():.4f}")
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        print("-" * 60)

        results.append({
            'name': name,
            'best_params': rs.best_params_,
            'model': best_model,
            'cv_auc_mean': cv_auc_scores.mean(),
            'cv_auc_std': cv_auc_scores.std(),
            'f1': f1,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'auc': auc
            })

    # Build a soft voting ensemble using the tuned estimators (if all present)
    ensemble_estimators = []
    for r in results:
        ensemble_estimators.append((r['name'], r['model']))

    if ensemble_estimators:
        print("\nTraining Voting (soft) Ensemble of tuned models...")
        ensemble = VotingClassifier(estimators=ensemble_estimators, voting='soft', n_jobs=-1)
        ensemble.fit(X_train, y_train)

        y_pred = ensemble.predict(X_test)
        y_proba = ensemble.predict_proba(X_test)[:, 1] if hasattr(ensemble, 'predict_proba') else None

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan
        cv_auc_scores = cross_val_score(ensemble, X_train, y_train, cv=StratifiedKFold(5), scoring='roc_auc', n_jobs=-1)

        print("\nEnsemble Results:")
        print(f"Test Accuracy: {acc:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall: {rec:.4f}")
        if not np.isnan(auc):
            print(f"AUC: {auc:.4f}")
        print(f"CV ROC AUC Mean: {cv_auc_scores.mean():.4f}")
        print(f"CV ROC AUC Std: {cv_auc_scores.std():.4f}")
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        print("-" * 60)

        results.append({
            'name': 'Ensemble',
            'model': ensemble,
            'cv_auc_mean': cv_auc_scores.mean(),
            'cv_auc_std': cv_auc_scores.std(),
            'f1': f1,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'auc': auc,
            'best_params': None
        })


    # Save results DataFrame to CSV in training_logs
    results_df = pd.DataFrame(results)
    results_csv_path = os.path.join("training_logs", "model_training_results.csv")
    results_df.to_csv(results_csv_path, index=False)
    print(f"\n***** Training results saved to {results_csv_path} *****")


    # Pass results to selection
    model_selection(results, scaler)


# -----------------
# MODEL SELECTION
# -----------------
def model_selection(results, scaler):
    """
    Choose best model based on a business-oriented composite metric:
    composite = 0.6 * precision_positive + 0.4 * roc_auc
    Rationale:
      - In lending, false approvals are costly -> precision on approved (positive) is important.
      - AUC gives global separability.
    """
    if not results:
        print("No models available for selection.")
        return

    # Fill missing auc with zero to avoid errors
    for r in results:
        if r.get('auc') is None or (isinstance(r.get('auc'), float) and np.isnan(r.get('auc'))):
            r['auc'] = 0.0

    # Compute composite score
    for r in results:
        r['composite_score'] = 0.6 * r.get('precision', 0.0) + 0.4 * r.get('auc', 0.0)

    # Choose best by composite_score
    best_result = max(results, key=lambda x: x['composite_score'])
    best_model = best_result['model']
    best_name = best_result['name']

    print(f"\nBest Model Based on Composite Business Metric: {best_name}")
    print(f"Composite Score: {best_result['composite_score']:.4f}")
    print(f"Precision: {best_result.get('precision', 0.0):.4f}")
    print(f"AUC: {best_result.get('auc', 0.0):.4f}")
    print(f"F1 Score: {best_result.get('f1', 0.0):.4f}")
    print(f"Accuracy: {best_result.get('accuracy', 0.0):.4f}")
    print(f"CV ROC AUC Mean: {best_result.get('cv_auc_mean', 0.0):.4f}")
    print(f"CV ROC AUC Std: {best_result.get('cv_auc_std', 0.0):.4f}")

    # Save model
    os.makedirs("model", exist_ok=True)
    model_path = os.path.join("model", "final_model_advanced.pkl")
    scaler_path = os.path.join("model", "scaler_advanced.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)

    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"\n***** Saved: {model_path} and {scaler_path} *****")


# ----------------
# MAIN EXECUTION
# ----------------
if __name__ == "__main__":
    # Read data (matches your original path; adjust if needed)
    data_path = os.path.join("data", "loan_prediction.csv")
    print(f"Loading data from: {data_path}")
    data = pd.read_csv(data_path)

    warnings.filterwarnings("ignore", category=UserWarning)

    # Preprocess
    X, y, scaler = preprocess_data(data)

    # Save feature columns in exact order
    feature_cols = X.columns.tolist()
    with open("model/feature_cols.pkl", "wb") as f:
        pickle.dump(feature_cols, f)

    # Train-test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )

    # Train models and select best
    train_models(X_train, X_test, y_train, y_test, scaler)

    sys.stdout = sys.__stdout__
