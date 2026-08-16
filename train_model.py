import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("student_data.csv")

# Input features
features = [
    "study_hours",
    "attendance",
    "previous_score",
    "assignment_score",
    "sleep_hours",
    "internet_access",
    "extracurricular"
]

X = df[features]
y = df["performance_score"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Test model
prediction = model.predict(X_test)

mae = mean_absolute_error(y_test, prediction)
r2 = r2_score(y_test, prediction)

print("---------------------------------------")
print("STUDENT PERFORMANCE PREDICTOR")
print("---------------------------------------")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 3))

# Save model
joblib.dump(model, "student_performance_model.pkl")

print("---------------------------------------")
print("Model trained successfully!")
print("Model saved as:")
print("student_performance_model.pkl")
print("---------------------------------------")