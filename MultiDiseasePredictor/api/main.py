from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# ---------- Load Models & Scalers with correct paths ----------

# Base directory = D:\MultiDiseasePredictor
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # api folder
BASE_DIR = os.path.dirname(BASE_DIR)  # go one level up → project root
MODELS_DIR = os.path.join(BASE_DIR, "models")

diabetes_model = joblib.load(os.path.join(MODELS_DIR, "diabetes_model.joblib"))
diabetes_scaler = joblib.load(os.path.join(MODELS_DIR, "diabetes_scaler.joblib"))

heart_model = joblib.load(os.path.join(MODELS_DIR, "heart_model.joblib"))
heart_scaler = joblib.load(os.path.join(MODELS_DIR, "heart_scaler.joblib"))

kidney_model = joblib.load(os.path.join(MODELS_DIR, "kidney_model.joblib"))
kidney_scaler = joblib.load(os.path.join(MODELS_DIR, "kidney_scaler.joblib"))

# liver model filenames
liver_model = joblib.load(os.path.join(MODELS_DIR, "liver_clean_model.joblib"))
liver_scaler = joblib.load(os.path.join(MODELS_DIR, "liver_clean_scaler.joblib"))


# ---------- Helper Function ----------
def make_prediction(model, scaler, data):
    """Helper to scale + predict"""
    arr = np.array(data).reshape(1, -1)
    scaled = scaler.transform(arr)
    pred = model.predict(scaled)[0]
    return int(pred)


# ---------- Default API ----------
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Multi Disease Predictor API is running"})


# ---------- DIABETES ----------
@app.route("/predict/diabetes", methods=["POST"])
def predict_diabetes():
    body = request.get_json()
    data = body.get("data", None)

    if data is None:
        return jsonify({"error": "Missing 'data' in JSON body"}), 400

    pred = make_prediction(diabetes_model, diabetes_scaler, data)
    result_text = "Diabetes Detected" if pred == 1 else "No Diabetes"

    return jsonify({
        "prediction": pred,
        "result": result_text
    })


# ---------- HEART ----------
@app.route("/predict/heart", methods=["POST"])
def predict_heart():
    body = request.get_json()
    data = body.get("data", None)

    if data is None:
        return jsonify({"error": "Missing 'data' in JSON body"}), 400

    pred = make_prediction(heart_model, heart_scaler, data)
    result_text = "Heart Disease Detected" if pred == 1 else "No Heart Disease"

    return jsonify({
        "prediction": pred,
        "result": result_text
    })


# ---------- KIDNEY ----------
@app.route("/predict/kidney", methods=["POST"])
def predict_kidney():
    body = request.get_json()
    data = body.get("data", None)

    if data is None:
        return jsonify({"error": "Missing 'data' in JSON body"}), 400

    pred = make_prediction(kidney_model, kidney_scaler, data)
    result_text = "Kidney Disease Detected" if pred == 1 else "No Kidney Disease"

    return jsonify({
        "prediction": pred,
        "result": result_text
    })


# ---------- LIVER ----------
@app.route("/predict/liver", methods=["POST"])
def predict_liver():
    body = request.get_json()
    data = body.get("data", None)

    if data is None:
        return jsonify({"error": "Missing 'data' in JSON body"}), 400

    pred = make_prediction(liver_model, liver_scaler, data)
    result_text = "Liver Disease Detected" if pred == 1 else "No Liver Disease"

    return jsonify({
        "prediction": pred,
        "result": result_text
    })


# ---------- ✔ NEW DASHBOARD SUMMARY API ----------
@app.route("/stats/summary", methods=["GET"])
def stats_summary():
    sample_data = {
        "total_predictions": 123,
        "predictions_today": 10,
        "most_used": {"disease": "diabetes", "count": 50},
        "avg_accuracy": 0.85,
        "predictions_last_7_days": [12, 15, 10, 8, 18, 20, 30],
        "by_disease": {"diabetes": 50, "heart": 30, "kidney": 25, "liver": 18}
    }
    return jsonify(sample_data)


# ---------- Run Server ----------
if __name__ == "__main__":
    # host='0.0.0.0' to allow outside access
    app.run(host="0.0.0.0", port=5000, debug=True)
