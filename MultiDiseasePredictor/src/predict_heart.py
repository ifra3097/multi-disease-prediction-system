import joblib
import numpy as np

# Load model and scaler
model = joblib.load("C://Users//DELL//Desktop//MultiDiseasePridictor//models//heart_model.joblib")
scaler = joblib.load("C://Users//DELL//Desktop//MultiDiseasePridictor//models//heart_scaler.joblib")

def predict_heart(input_data):
    # Convert to numpy & reshape
    data = np.array(input_data).reshape(1, -1)

    # Scale input
    data_scaled = scaler.transform(data)

    # Predict
    prediction = model.predict(data_scaled)

    return "Heart Disease Detected" if prediction[0] == 1 else "No Heart Disease"

# Example input (9 features only)
# [Age, Sex, ChestPain, RestingBP, Cholesterol, FastingBS, MaxHR, ExerciseAngina, Oldpeak]

result = predict_heart([63, 1, 3, 145, 233, 1, 150, 0, 2.3])
print(result)