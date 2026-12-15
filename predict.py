import os
import pandas as pd
import numpy as np
import joblib

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "models", "binary_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

FEATURE_NAMES = [
    "Unnamed: 0",
    "rate",
    "sttl",
    "sload",
    "dload",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "ct_src_ltm",
    "ct_srv_dst",
    "state_CON",
    "state_INT",
]

# load trained model and scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

def predict_intrusion(input_data):
    """
    input_data = list of feature values from web form (15 features)
    """

    if len(input_data) != len(FEATURE_NAMES):
        raise ValueError(f"Expected {len(FEATURE_NAMES)} input features, got {len(input_data)}")

    input_df = pd.DataFrame([input_data], columns=FEATURE_NAMES)

    # Apply same preprocessing used in training
    data = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(data)[0]

    if prediction == 0:
        return "Normal Traffic"
    else:
        return "⚠️ Attack Detected"