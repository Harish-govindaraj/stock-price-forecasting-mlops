# RollNo: 727823TUAM015

import pandas as pd
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

print("RollNo:", "727823TUAM015")

# MLflow setup
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("SKCT_727823TUAM015_StockPriceForecasting")

# Load test data
X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv").values.ravel()

# 👉 Replace this run_id with BEST RUN from MLflow UI
run_id = "57a9ed5afa7b4cfa98aea4e27d18491b"

# Load model
model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

# Predictions
y_pred = model.predict(X_test)

# Metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Print results
print("\nModel Evaluation Results:")
print("RMSE:", rmse)
print("R2 Score:", r2)

# Log evaluation
with mlflow.start_run():
    mlflow.log_metric("test_RMSE", rmse)
    mlflow.log_metric("test_R2_score", r2)

print("\nEvaluation completed successfully!")