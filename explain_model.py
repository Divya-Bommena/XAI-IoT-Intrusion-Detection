import os

import shap
import joblib
import pandas as pd
from predict import FEATURE_NAMES

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "models", "binary_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "dataset", "bin_data.csv")

model = joblib.load(MODEL_PATH)

# Use the same feature names as the prediction pipeline for SHAP inputs
feature_names = FEATURE_NAMES

# Initialize SHAP explainer for the model
explainer = shap.TreeExplainer(model)
