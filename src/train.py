import os
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from data_ingestion import load_data
from preprocessing import preprocess

def train_models():
    os.makedirs("models", exist_ok=True)

    # Load Data
    dataset = load_data()

    # Preprocess Data
    dataset = preprocess(dataset)

    # Features & Target
    X = dataset.drop("SalePrice", axis=1)
    y = dataset["SalePrice"]

    # Categorical Columns
    cat_cols = X.select_dtypes(
        include = ["object"]
    ).columns

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers = [
            (
                "cat", OneHotEncoder(drop = "first", handle_unknown = "ignore"), cat_cols
            )
        ],
        remainder = "passthrough"
    )

    # Models
    linear_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ])

    tree_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", DecisionTreeRegressor(random_state = 42))
    ])

    rf_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(random_state = 42))
    ])

    xgb_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(random_state = 42, objective = "reg:squarederror"))
    ])

    # Train Base Models
    linear_model.fit(X_train, y_train)
    tree_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)
    xgb_model.fit(X_train, y_train)

    # Random Forest Tuning
    rf_params = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [None, 10, 20, 30, 40],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2"]
    }

    rf_search = RandomizedSearchCV(
        estimator = rf_model,
        param_distributions = rf_params,
        n_iter = 20,
        cv = 5,
        scoring = "r2",
        random_state = 42,
        n_jobs = -1
    )

    rf_search.fit(X_train, y_train)

    best_rf = rf_search.best_estimator_

    # XGBoost Tuning
    xgb_params = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5]
    }

    xgb_search = RandomizedSearchCV(
        estimator = xgb_model,
        param_distributions = xgb_params,
        n_iter = 20,
        cv = 5,
        scoring = "r2",
        random_state = 42,
        n_jobs = -1
    )

    xgb_search.fit(X_train, y_train)

    best_xgb = xgb_search.best_estimator_

    # Save Models
    joblib.dump(
        linear_model, "models/linear_model.pkl"
    )

    joblib.dump(
        tree_model, "models/tree_model.pkl"
    )

    joblib.dump(
        rf_model, "models/rf_model.pkl"
    )

    joblib.dump(
        best_rf, "models/best_rf_model.pkl"
    )

    joblib.dump(
        xgb_model, "models/xgb_model.pkl"
    )

    joblib.dump(
        best_xgb, "models/best_xgb_model.pkl"
    )

    print("Models trained and saved successfully.")

if __name__ == "__main__":
    train_models()