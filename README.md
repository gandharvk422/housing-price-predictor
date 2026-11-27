# Housing Price Predictor

An end-to-end ML and MLOps project on the Ames Housing dataset: data ingestion, preprocessing, model comparison with hyperparameter tuning, experiment tracking with MLflow, a FastAPI prediction service, Docker packaging, and a GitHub Actions CI pipeline.

## Results

Four algorithms (Linear Regression, Decision Tree, Random Forest, XGBoost), with Random Forest and XGBoost also tuned using `RandomizedSearchCV` (20 iterations, 5-fold CV). That gives 6 model variants. Metrics are on an 80/20 hold-out split (`random_state=42`).

| Model | R² Score | MAE | MSE | RMSE | CV Mean R² |
|---|---|---|---|---|---|
| Best XGBoost | 0.904883 | 0.090137 | 0.017750 | 0.133228 | 0.889942 |
| Linear Regression | 0.893780 | 0.090210 | 0.019822 | 0.140790 | 0.824789 |
| Random Forest | 0.883918 | 0.099923 | 0.021662 | 0.147181 | 0.861721 |
| XGBoost | 0.880100 | 0.102313 | 0.022375 | 0.149582 | 0.854735 |
| Best Random Forest | 0.853122 | 0.106501 | 0.027409 | 0.165557 | 0.853466 |
| Decision Tree | 0.770482 | 0.152785 | 0.042831 | 0.206956 | 0.711609 |

> **Note:** the target is transformed with `log1p(SalePrice)`, so MAE, MSE and RMSE are in log-price units, not dollars. The API converts predictions back with `expm1`.

## Pipeline

```
OpenML (Ames, ID 42165) -> preprocessing -> train 6 model variants -> evaluate -> MLflow
                                                   |
                                      best XGBoost -> FastAPI /predict -> Docker
```

- **Ingestion** (`src/data_ingestion.py`): pulls the dataset from OpenML.
- **Preprocessing** (`src/preprocessing.py`): median and "none/absent" imputation, `log1p` on skewed numeric columns and on the target.
- **Training** (`src/train.py`): sklearn `Pipeline` with one-hot encoding, 4 baselines + 2 tuned models, saved with joblib.
- **Evaluation** (`src/evaluate.py`): R², MAE, MSE, RMSE and 5-fold CV, written to `reports/model_evaluation.csv`.
- **Tracking** (`src/mlflow_tracking.py`): logs each model's metrics and artifact to MLflow (SQLite backend).
- **Serving** (`app/main.py`): FastAPI with a Pydantic-validated `POST /predict`.

## CI

`.github/workflows/ci.yaml` runs on every push and pull request to `main`: it installs dependencies, runs the training pipeline, runs the evaluation pipeline, and builds the Docker image.

## Run it

```bash
git clone https://github.com/gandharvk422/housing-price-predictor
cd housing-price-predictor
pip install -r requirements.txt

python src/train.py            # creates models/
python src/evaluate.py         # creates reports/model_evaluation.csv
python src/mlflow_tracking.py  # logs runs to mlflow.db
```

MLflow UI:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

API:

```bash
uvicorn app.main:app --reload     # Swagger UI at http://127.0.0.1:8000/docs
```

Docker (training runs during the image build, so it needs internet access to reach OpenML):

```bash
docker build -t housing-price-predictor .
docker run -p 8000:8000 housing-price-predictor
```

## Project structure

```
app/main.py              FastAPI service
src/                     ingestion, preprocessing, train, evaluate, predict, mlflow_tracking
notebooks/eda.ipynb      exploratory analysis
.github/workflows/       CI
Dockerfile
```

`models/`, `reports/`, `mlruns/` and `mlflow.db` are generated and git-ignored.

## Limitations and next steps

- Imputation statistics are computed before the train/test split, which leaks a small amount of information. Moving imputation inside the sklearn pipeline would fix it.
- The CV scores for the tuned models are computed on the same training data used for tuning, so they are slightly optimistic.
- CI checks that the pipelines run, but there are no unit tests yet.
- Next: pin dependency versions, add tests, deploy the API, add drift monitoring.

## Author

Gandharv Kulkarni · [LinkedIn](https://www.linkedin.com/in/gandharvk422) · [GitHub](https://github.com/gandharvk422)
