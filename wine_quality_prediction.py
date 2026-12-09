# winequalityprediction.py
import pickle
import numpy as np
from pathlib import Path

BASE = Path(__file__).parent

def load_model_and_scaler(model_path="model.pkl", scaler_path="scaler.pkl"):
    model_file = BASE / model_path
    scaler_file = BASE / scaler_path
    if not model_file.exists() or not scaler_file.exists():
        raise FileNotFoundError("model.pkl or scaler.pkl not found. Train and save your model first.")
    model = pickle.load(open(model_file, "rb"))
    scaler = pickle.load(open(scaler_file, "rb"))
    return model, scaler

model, scaler = load_model_and_scaler()

def predict_and_proba(feature_list):
    """
    feature_list: list or 1D numpy array of length 11 (order must match training)
    returns: (pred_label, probability_percent)
    """
    arr = np.array([feature_list], dtype=float)
    arr_scaled = scaler.transform(arr)
    pred = model.predict(arr_scaled)[0]
    # try predict_proba -> else fallback confidence 100 for predicted class
    try:
        proba = model.predict_proba(arr_scaled)[0]
        confidence = float(proba[pred]) * 100.0
    except Exception:
        # fallback: if no predict_proba, use 100 for predicted class
        confidence = 100.0
    return int(pred), round(confidence, 2)
