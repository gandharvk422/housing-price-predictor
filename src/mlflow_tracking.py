import warnings
warnings.filterwarnings("ignore")

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error

from data_ingestion import load_data
from preprocessing import preprocess

def load_models():
    models = {
        "Linear Regression": joblib.load("models/linear_model.pkl"),
        "Decision Tree": joblib.load("models/tree_model.pkl"),
        "Random Forest Baseline": joblib.load("models/linear_model.pkl"),
        "XGBoost Baseline": joblib.load("models/linear_model.pkl"),
        "Random Forest Tuned": joblib.load("models/linear_model.pkl"),
        "XGBoost Tuned": joblib.load("models/linear_model.pkl"),
    }

    return models

def evaluate_model(model, X_train, X_test, y_train, y_test):
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    cv_score = cross_val_score(model, X_train, y_train, cv=5).mean()

    return {
        "R2 Score": r2,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "CV Score": cv_score
    }

def main():
    dataset = load_data()
    dataset = preprocess(dataset)

    X = dataset.drop("SalePrice", axis=1)
    y = dataset["SalePrice"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = load_models()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment("House Price Prediction")

    for name, model in models.items():
        with mlflow.start_run(run_name = name):
            metrics = evaluate_model(model, X_train, X_test, y_train, y_test)
            mlflow.log_param("model", name)

            for key, value in metrics.items():
                mlflow.log_metric(key, value)
            
            mlflow.sklearn.log_model(model, artifact_path = "model")

            print(f"Logged {name}")

if __name__ == '__main__':
    main()