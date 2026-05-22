import joblib
import numpy as np

# Load model and scaler
model = joblib.load("C://Users//DELL//Desktop//MultiDiseasePridictor//models//kidney_model.joblib")
scaler = joblib.load("C://Users//DELL//Desktop//MultiDiseasePridictor//models//kidney_scaler.joblib")

def predict_kidney(input_data):
    data = np.array(input_data).reshape(1, -1)
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)
    
    return "Kidney Disease Detected" if prediction[0] == 1 else "No Kidney Disease"

# Example Input in this exact order:
# [Age, BloodPressure, SpecificGravity, Albumin, Sugar, RBC, BloodGlucose, BloodUrea, SerumCreatinine]

result = predict_kidney([60, 80, 1.015, 3, 0, 1, 150, 45, 1.2])
print(result)