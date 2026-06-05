import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error

from data_ingestion import load_data
from preprocessing import preprocess

def load_models():

    models = {
        "Linear Regression": joblib.load("models/linear_model.pkl"),
        "Decision Tree": joblib.load("models/tree_model.pkl"),
        "Random Forest": joblib.load("models/rf_model.pkl"),
        "XGBoost": joblib.load("models/xgb_model.pkl"),
        "Best Random Forest": joblib.load("models/best_rf_model.pkl"),
        "Best XGBoost": joblib.load("models/best_xgb_model.pkl")
    }

    return models

def evaluate_models():
    print("Loading data...")

    dataset = load_data()
    dataset = preprocess(dataset)

    X = dataset.drop("SalePrice", axis=1)
    y = dataset["SalePrice"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = load_models()

    results = []

    for name, model in models.items():
        print(f"Evaluating: {name}")

        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        cv_mean = cv_scores.mean()

        results.append({
            "Model": name,
            "R2 Score": round(r2, 6),
            "MAE": round(mae, 6),
            "MSE": round(mse, 6),
            "RMSE": round(rmse, 6),
            "CV Mean R2": round(cv_mean, 6)
        })

    scores = pd.DataFrame(results)
    scores = scores.sort_values(
        by = "R2 Score",
        ascending = False
    )

    print("\n")
    print("=" * 80)
    print("Model Comparison")
    print("=" * 80)
    print(scores)
    print("=" * 80)

    os.makedirs("reports", exist_ok = True)

    scores.to_csv("reports/model_evaluation.csv", index = False)

    print(
        "\nSaved results to:"
        "\nreports/model_comparison.csv"
        )
    
    return scores

if __name__ == "__main__":
    evaluate_models()