import joblib
import numpy as np

model = joblib.load("C://Users//DELL//Desktop//MultiDiseasePridictor//models//liver_clean_model.joblib")
scaler = joblib.load("C://Users//DELL//Desktop//MultiDiseasePridictor//models//liver_clean_scaler.joblib")

def predict_liver(input_data):
    data = np.array(input_data).reshape(1,-1)
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)

    return "Liver Disease Detected" if prediction[0] == 1 else "No Liver Disease"

# Example
test_input = [65,0,0.7,187,16,15,6.8,3.3,0.9,0.4]
print(predict_liver(test_input))