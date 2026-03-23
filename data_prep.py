# RollNo: 727823TUAM003

import pandas as pd
from sklearn.model_selection import train_test_split
import datetime

print("RollNo:", "727823TUAM015")


# Load dataset
df = pd.read_csv("finance-charts-apple.csv")

# Rename columns (important fix)
df = df.rename(columns={
    'AAPL.Open': 'open',
    'AAPL.High': 'high',
    'AAPL.Low': 'low',
    'AAPL.Close': 'close',
    'AAPL.Volume': 'volume'
})

# Convert date → numeric
df['Date'] = pd.to_datetime(df['Date'])
df['Date'] = df['Date'].map(lambda x: x.toordinal())

# Remove missing values
df = df.dropna()

# Features and target
X = df[['Date', 'open', 'high', 'low', 'volume']]
y = df['close']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Save files
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("Stock data preprocessing completed!")