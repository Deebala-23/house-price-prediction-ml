# HOUSE PRICE PREDICTION SYSTEM
# Codomax AI & ML Internship - Week 4

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Libraries imported successfully!")

# Load dataset
housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"] = housing.target

print("\nDataset Loaded Successfully!")
print(df.head())

# Dataset information
print("\nDataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# Data cleaning
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates()

df = df.fillna(df.mean(numeric_only=True))

print("\nData Cleaning Completed!")
print("Updated Dataset Shape:", df.shape)

# Exploratory Data Analysis
plt.figure(figsize=(8, 5))
plt.hist(df["Price"], bins=30)
plt.title("House Price Distribution")
plt.xlabel("House Price (in $100,000)")
plt.ylabel("Frequency")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.show()

# Average house price
average_price = df["Price"].mean()

print("\nAverage House Price:", round(average_price, 2))
print("Average Price in USD:", round(average_price * 100000, 2))

# Prepare features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Train Linear Regression model
model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Predict house prices
y_pred = model.predict(X_test)

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nActual vs Predicted Prices:")
print(results.head(10))

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results")
print("----------------------")
print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Actual vs predicted graph
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()

# Save trained model
model_data = {
    "model": model,
    "features": list(X.columns),
    "mae": mae,
    "rmse": rmse,
    "r2": r2
}

joblib.dump(model_data, "house_price_model.pkl")

print("\nModel Saved Successfully!")
print("File Name: house_price_model.pkl")

# Load saved model
loaded_data = joblib.load("house_price_model.pkl")

loaded_model = loaded_data["model"]

# Sample prediction
sample_house = X_test.iloc[[0]]

sample_prediction = loaded_model.predict(sample_house)[0]

print("\nSample House Details:")
print(sample_house)

print("\nPredicted House Price:")
print("$", round(sample_prediction * 100000, 2))

print("\nHouse Price Prediction Project Completed Successfully!")
