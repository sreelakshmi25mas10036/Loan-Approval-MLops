from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Load artifacts
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

@app.route("/")
def home():
    return "Loan Approval Prediction API Running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    input_data = pd.DataFrame([data])

    # Encode categorical
    for col in encoders:
        input_data[col] = encoders[col].transform(input_data[col])

    # Scale
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    result = "Approved" if prediction == 1 else "Rejected"

    return jsonify({"Loan_Status": result})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)