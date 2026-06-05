# Housing Price Predictor

## Overview

Housing Price Predictor is an end-to-end Machine Learning and MLOps project built using the Ames Housing Dataset. The project covers the complete machine learning lifecycle, including data ingestion, preprocessing, model training, hyperparameter tuning, evaluation, experiment tracking with MLflow, model serving using FastAPI, and containerization using Docker.

The objective of this project is to predict residential property prices based on various housing features while following industry-standard machine learning and MLOps practices.

## Features

* Data Ingestion using OpenML
* Exploratory Data Analysis (EDA)
* Data Preprocessing
* Missing Value Handling
* Feature Engineering
* One-Hot Encoding
* Multiple Regression Models
* Hyperparameter Tuning using RandomizedSearchCV
* Model Evaluation and Comparison
* MLflow Experiment Tracking
* FastAPI Inference API
* Docker Containerization

## Dataset

**Dataset:** Ames Housing Dataset

**Source:** OpenML Dataset ID 42165

**Target Variable:** SalePrice

The dataset contains detailed information about residential properties, including neighborhood information, construction details, house quality, basement features, garage information, and several other property-related attributes.

## Models Used

### Baseline Models

* Linear Regression
* Decision Tree Regressor
* Random Forest Regressor
* XGBoost Regressor

### Tuned Models

* Random Forest Regressor
* XGBoost Regressor

## Evaluation Metrics

The models are evaluated using:

* R² Score
* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* 5-Fold Cross Validation Score

## Project Structure

```text
Housing Price Predictor/
│
├── app/
│   └── main.py
│
├── notebooks/
│   └── eda.ipynb
│
├── src/
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── mlflow_tracking.py
│
├── models/
├── reports/
│
├── Dockerfile
├── requirements.txt
├── README.md
├── .gitignore
└── mlflow.db
```

## Installation

Clone the repository:

```bash
git clone https://www.github.com/gandharvk422/housing-price-predictor
cd housing-price-predictor
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Training Models

The trained model files are not stored in the repository.

Generate them locally using:

```bash
python src/train.py
```

This command creates all trained model files inside the `models/` directory.

## Model Evaluation

Run:

```bash
python src/evaluate.py
```

This command generates evaluation reports inside the `reports/` directory.

## MLflow Experiment Tracking

Track experiments:

```bash
python src/mlflow_tracking.py
```

Launch MLflow UI:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
```

Open:

```text
http://127.0.0.1:5000
```

## FastAPI Inference API

Run:

```bash
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

The Swagger UI can be used to test predictions interactively.

## Docker

Build the Docker image:

```bash
docker build -t housing-price-predictor .
```

Run the container:

```bash
docker run -p 8000:8000 housing-price-predictor
```

Open:

```text
http://localhost:8000/docs
```

During Docker image creation, the training pipeline is executed automatically to generate all required model files inside the container.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* MLflow
* FastAPI
* Docker
* Joblib
* OpenML
* Pydantic

## Generated Artifacts

The following files and folders are generated automatically and are excluded from version control:

```text
models/
reports/
mlruns/
mlflow.db
```

## Future Improvements

* GitHub Actions CI/CD
* Cloud Deployment
* Model Monitoring
* Automated Retraining
* Streamlit Frontend
* Model Registry Integration

## Author

**Gandharv Kulkarni**

GitHub: https://github.com/gandharvk422

LinkedIn: https://www.linkedin.com/in/gandharvk422