import joblib
import numpy as np

# Load model and scaler
model = joblib.load("C:\\Users\\DELL\\Desktop\\MultiDiseasePridictor\\models\\diabetes_model.joblib")
scaler = joblib.load("C:\\Users\\DELL\\Desktop\\MultiDiseasePridictor\\models\\diabetes_scaler.joblib")

def predict_diabetes(input_data):
    # Convert input to numpy array
    data = np.array(input_data).reshape(1, -1)

    # Scale data
    data_scaled = scaler.transform(data)

    # Predict
    prediction = model.predict(data_scaled)

    if prediction[0] == 1:
        return "Diabetes Detected"
    else:
        return "No Diabetes"

# Example test input (replace values as needed)
test_input = [6,148,72,35,0,33.6,0.627,50]
print(predict_diabetes(test_input))