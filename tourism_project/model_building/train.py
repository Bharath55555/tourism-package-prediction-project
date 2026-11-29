
import os
import joblib
import pandas as pd
import mlflow
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report)
# Same server the pipeline starts (http://localhost:5000)
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("MLOps_experiment")

DATA_DIR = "tourism_project/data"
MODEL_DIR = "tourism_project/deployment"
os.makedirs(MODEL_DIR, exist_ok=True)

# Import necessary metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)

# Load train/test splits from the previous job
X_train = pd.read_csv(f"{DATA_DIR}/X_train.csv")
X_test = pd.read_csv(f"{DATA_DIR}/X_test.csv")
y_train = pd.read_csv(f"{DATA_DIR}/y_train.csv").squeeze()
y_test = pd.read_csv(f"{DATA_DIR}/y_test.csv").squeeze()

# Handle class imbalance (about 80/20)
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# Model and hyperparameter grid
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}
base_model = XGBClassifier(
    random_state=42,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
)

with mlflow.start_run(run_name="xgboost_tuning"):
    grid = GridSearchCV(base_model, param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)

    # Log every tuned parameter combination as a nested run
    results = grid.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(nested=True, run_name=f"trial_{i}"):
            mlflow.log_params(results["params"][i])
            mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
            mlflow.log_metric("std_cv_f1", results["std_test_score"][i])

    # Log the best parameters on the parent run
    best_model = grid.best_estimator_
    mlflow.log_params(grid.best_params_)
    mlflow.log_metric("best_cv_f1", grid.best_score_)
    print("Best params:", grid.best_params_)

    # Evaluate on train and test
    for name, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
        pred = best_model.predict(X)
        proba = best_model.predict_proba(X)[:, 1]
        mlflow.log_metric(f"{name}_accuracy", accuracy_score(y, pred))
        mlflow.log_metric(f"{name}_precision", precision_score(y, pred))
        mlflow.log_metric(f"{name}_recall", recall_score(y, pred))
        mlflow.log_metric(f"{name}_f1", f1_score(y, pred))
        mlflow.log_metric(f"{name}_roc_auc", roc_auc_score(y, proba))

    test_pred = best_model.predict(X_test)
    print(classification_report(y_test, test_pred))

    # Save the model and the exact feature columns for the Streamlit app
    model_path = f"{MODEL_DIR}/best_model.joblib"
    cols_path = f"{MODEL_DIR}/feature_columns.joblib"
    joblib.dump(best_model, model_path)
    joblib.dump(list(X_train.columns), cols_path)
    mlflow.log_artifact(model_path)
    mlflow.log_artifact(cols_path)
    print("Model and column list saved to", MODEL_DIR)
