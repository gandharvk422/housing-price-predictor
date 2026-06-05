import joblib

model = joblib.load("models/best_xgb_model.pkl")

print(model.named_steps["preprocessor"].feature_names_in_)