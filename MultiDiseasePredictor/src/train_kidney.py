import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import os
import joblib

# Load dataset
df = pd.read_csv("C:/Users/DELL/Desktop/MultiDiseasePridictor/data/kidney.csv")
print("Column in dataset:",df.columns)

# Split into features and target
X = df.drop("Outcome", axis=1)   # 9 features
y = df["Outcome"]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standard scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model training
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# Evaluation
y_pred = model.predict(X_test_scaled)
print("Kidney Model Accuracy:", accuracy_score(y_test, y_pred))

# Save model and scaler
os.makedirs("C://Users//DELL//Desktop//MultiDiseasePridictor//models", exist_ok=True)

joblib.dump(model, "C://Users//DELL//Desktop//MultiDiseasePridictor//models//kidney_model.joblib")
joblib.dump(scaler, "C://Users//DELL//Desktop//MultiDiseasePridictor//models//kidney_scaler.joblib")

print("Kidney Model Saved Successfully!")