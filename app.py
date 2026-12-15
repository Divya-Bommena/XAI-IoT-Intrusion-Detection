import os
import re
import pandas as pd
from flask import Flask, render_template, request
from predict import FEATURE_NAMES, predict_intrusion, scaler, model
from explain_model import explainer
from alert_system import send_alert

template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "templates"))
app = Flask(__name__, template_folder=template_dir)

# Home page
@app.route("/")
def home():
    return render_template("index.html")

def parse_float(field_name, value):
    if value is None or value.strip() == "":
        raise ValueError(f"Missing value for {field_name}")

    cleaned = value.strip().replace(",", ".")
    match = re.search(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", cleaned)
    if not match:
        raise ValueError(f"Invalid numeric value for {field_name}: {value}")

    return float(match.group(0))


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get values from form
        id_val = parse_float("id", request.form.get("id"))
        rate = parse_float("rate", request.form.get("rate"))
        sttl = parse_float("sttl", request.form.get("sttl"))
        sload = parse_float("sload", request.form.get("sload"))
        dload = parse_float("dload", request.form.get("dload"))
        ct_srv_src = parse_float("ct_srv_src", request.form.get("ct_srv_src"))
        ct_state_ttl = parse_float("ct_state_ttl", request.form.get("ct_state_ttl"))
        ct_dst_ltm = parse_float("ct_dst_ltm", request.form.get("ct_dst_ltm"))
        ct_src_dport_ltm = parse_float("ct_src_dport_ltm", request.form.get("ct_src_dport_ltm"))
        ct_dst_sport_ltm = parse_float("ct_dst_sport_ltm", request.form.get("ct_dst_sport_ltm"))
        ct_dst_src_ltm = parse_float("ct_dst_src_ltm", request.form.get("ct_dst_src_ltm"))
        ct_src_ltm = parse_float("ct_src_ltm", request.form.get("ct_src_ltm"))
        ct_srv_dst = parse_float("ct_srv_dst", request.form.get("ct_srv_dst"))
        state_CON = parse_float("state_CON", request.form.get("state_CON"))
        state_INT = parse_float("state_INT", request.form.get("state_INT"))

        features = [
            id_val,
            rate,
            sttl,
            sload,
            dload,
            ct_srv_src,
            ct_state_ttl,
            ct_dst_ltm,
            ct_src_dport_ltm,
            ct_dst_sport_ltm,
            ct_dst_src_ltm,
            ct_src_ltm,
            ct_srv_dst,
            state_CON,
            state_INT,
        ]

        # Predict
        result = predict_intrusion(features)

        # Create SHAP explanation for this exact input
        input_df = pd.DataFrame([features], columns=FEATURE_NAMES)
        shap_values = explainer.shap_values(input_df)
        class_index = 1 if "Attack" in result else 0
        if isinstance(shap_values, list):
            shap_for_class = shap_values[class_index][0]
        else:
            shap_for_class = shap_values[0, :, class_index]

        contributions = dict(zip(FEATURE_NAMES, shap_for_class.tolist()))

        # Send alert if attack detected
        if "Attack" in result:
            send_alert(result)

        return render_template("index.html", prediction=result, contributions=contributions)

    except Exception as e:
        return render_template("index.html", prediction=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)