import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Read house data
data = pd.read_csv("data/houses.csv")

# Input features
X = data[["size", "bedrooms", "bathrooms"]]

# House prices
y = data["price"]

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Save the trained model
joblib.dump(model, "house_model.pkl")

print("Model trained and saved successfully!")