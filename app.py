from flask import Flask, render_template, request, jsonify
import pickle
import json
import os
import numpy as np
import pandas as pd
from config import CONFIG

app = Flask(__name__)

# Paths to artifacts
MODELS_DIR = CONFIG["output_paths"]["models"]

# Load the deployment package
with open(os.path.join(MODELS_DIR, "best_model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(MODELS_DIR, "preprocessor.pkl"), "rb") as f:
    preprocessor = pickle.load(f)
with open(os.path.join(MODELS_DIR, "selector.pkl"), "rb") as f:
    selector = pickle.load(f)

UI_FEATURES = {
    "age": "Age (years)", "bp": "Blood Pressure (mm/Hg)", "bgr": "Blood Glucose Random (mgs/dl)",
    "bu": "Blood Urea (mgs/dl)", "sc": "Serum Creatinine (mgs/dl)", "sod": "Sodium (mEq/L)",
    "pot": "Potassium (mEq/L)", "hemo": "Hemoglobin (gms)", "pcv": "Packed Cell Volume",
    "wc": "White Blood Cell Count", "rc": "Red Blood Cell Count", "rbc": "Red Blood Cells",
    "pc": "Pus Cell", "pcc": "Pus Cell Clumps", "ba": "Bacteria", "htn": "Hypertension",
    "dm": "Diabetes Mellitus", "cad": "Coronary Artery Disease", "appet": "Appetite",
    "pe": "Pedal Edema", "ane": "Anemia"
}


@app.route("/")
def home():
    return render_template("index.html",
                           feature_items=UI_FEATURES.items(),
                           valid_ranges=CONFIG["preprocessing"]["physiologically_valid_ranges"])


@app.route("/predict", methods=["POST"])
def predict():
    try:
        ranges = CONFIG["preprocessing"]["physiologically_valid_ranges"]
        input_data = {}

        # 1. Strict Validation Loop
        for key in UI_FEATURES.keys():
            val = request.form.get(key)

            # Numeric Validation
            if key in ranges:
                try:
                    num_val = float(val)
                    min_v, max_v = ranges[key]
                    if num_val < min_v or num_val > max_v:
                        return jsonify({
                            "error": f"Out of Range: {UI_FEATURES[key]} must be between {min_v} and {max_v}.",
                            "field": key
                        }), 400
                    input_data[key] = [num_val]
                except (ValueError, TypeError):
                    return jsonify({"error": f"Invalid format for {UI_FEATURES[key]}", "field": key}), 400
            else:
                # Categorical Data
                input_data[key] = [val]

        # 2. Convert to DataFrame
        df = pd.DataFrame(input_data)

        # 3. Clinical Feature Engineering (Must match Phase 1 exactly)
        # Use valid, validated numbers for engineering
        sc_val = df["sc"].iloc[0]
        bu_val = df["bu"].iloc[0]
        df["egfr_proxy"] = 140.0 / (sc_val + 1.0)
        df["renal_score"] = (bu_val / 20.0) + (sc_val / 1.2)

        # 4. Multi-Stage Transformation & Inference
        X_proc = preprocessor.transform(df)
        X_sel = selector.transform(X_proc)

        probability = model.predict_proba(X_sel)[0, 1]
        prediction = 1 if probability > 0.5 else 0

        return jsonify({
            "prediction": prediction,
            "probability": round(float(probability), 4),
            "status": "Success"
        })

    except Exception as e:
        return jsonify({"error": f"System Error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5001)