import json
import joblib
from pathlib import Path
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Download real housing data
data = fetch_california_housing(as_frame=True)

X = data.data
y = data.target * 100000

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Test the model
predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)

print("Average prediction error: $", round(error, 2))

# Save the trained model
model_path = Path(__file__).parent / "california_model.pkl"
joblib.dump(model, model_path)

# Save performance results
metrics = {
    "mae": float(error),
    "r2": float(r2_score(y_test, predictions))
}

metrics_path = Path(__file__).parent / "metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)

print("Model performance saved!")
print("Real data model saved successfully!")