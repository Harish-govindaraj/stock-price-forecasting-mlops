# RollNo: 727823TUAM015

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import time
import os

print("RollNo:", "727823TUAM015")

# MLflow setup
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("SKCT_727823TUAM015_StockPriceForecasting")

mlflow.autolog()

# Load data
X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv").values.ravel()

# Models
models = [
    ("LinearRegression", LinearRegression()),
    ("RandomForest", RandomForestRegressor(n_estimators=50))
]

run_count = 0

for i in range(6):  # 6 x 2 = 12 runs
    for name, model in models:
        run_count += 1

        start = time.time()

        with mlflow.start_run():

            # Tags
            mlflow.set_tag("student_name", "Harish")
            mlflow.set_tag("roll_number", "727823TUAM015")
            mlflow.set_tag("dataset", "Stock_Data")
            mlflow.set_tag("model", name)

            # Train
            model.fit(X_train, y_train)

            # Predictions
            y_pred = model.predict(X_train)

            # Metrics (FIXED)
            rmse = np.sqrt(mean_squared_error(y_train, y_pred))
            r2 = r2_score(y_train, y_pred)

            mlflow.log_metric("RMSE", rmse)
            mlflow.log_metric("R2_score", r2)

            end = time.time()

            # Extra metrics
            mlflow.log_metric("training_time_seconds", end - start)

            model_size = os.path.getsize("train_pipeline.py") / (1024 * 1024)
            mlflow.log_metric("model_size_mb", model_size)

print("Total runs created:", run_count)