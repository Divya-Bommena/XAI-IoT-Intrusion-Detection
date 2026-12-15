import os
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")
BIN_DATA_PATH = os.path.join(BASE_DIR, "dataset", "bin_data.csv")
MULTI_DATA_PATH = os.path.join(BASE_DIR, "dataset", "multi_data.csv")

os.makedirs(MODELS_DIR, exist_ok=True)

# ==============================
# BINARY DATA PREPROCESSING
# ==============================
def preprocess_binary_data():

    df = pd.read_csv("dataset/bin_data.csv", encoding='utf-8')

    # Drop index column or ID column if present
    if 'Unnamed: 0' in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True)
    if 'id' in df.columns:
        df.drop('id', axis=1, inplace=True)

    # Encode categorical columns
    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col])

    # Split features and label
    X = df.drop('label', axis=1)
    y = df['label']

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Save scaler
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    return X_scaled, y


# ==============================
# MULTICLASS DATA PREPROCESSING
# ==============================
def preprocess_multiclass_data():

    df = pd.read_csv("dataset/multi_data.csv", encoding='utf-8')

    if 'Unnamed: 0' in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True)
    if 'id' in df.columns:
        df.drop('id', axis=1, inplace=True)

    # Encode categorical features
    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col])

    # Encode target labels
    label_encoder = LabelEncoder()
    df['label'] = label_encoder.fit_transform(df['label'])

    joblib.dump(label_encoder, os.path.join(MODELS_DIR, "label_encoder.pkl"))

    X = df.drop('label', axis=1)
    y = df['label']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    return X_scaled, y