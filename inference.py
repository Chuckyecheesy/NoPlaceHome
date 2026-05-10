import json
import joblib
import pandas as pd
import numpy as np
import os
from pathlib import Path

DEFAULT_LOCAL_MODEL_DIR = "./model"
DEFAULT_SAGEMAKER_MODEL_DIR = "/opt/ml/model/"
MODEL_DIR = os.getenv("MODEL_DIR", DEFAULT_LOCAL_MODEL_DIR)

if not Path(MODEL_DIR).exists() and Path(DEFAULT_SAGEMAKER_MODEL_DIR).exists():
    MODEL_DIR = DEFAULT_SAGEMAKER_MODEL_DIR

model = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
le_addr = joblib.load(os.path.join(MODEL_DIR, "le_addr.joblib"))
le_postal = joblib.load(os.path.join(MODEL_DIR, "le_postal.joblib"))
le_city = joblib.load(os.path.join(MODEL_DIR, "le_city.joblib"))

features = [
    "year", "month", "day", "day_of_week",
    "lag_1", "lag_7", "rolling_7", "rolling_14",
    "occupancy_rate_lag_1", "occupancy_rate_lag_7", "occupancy_rate_rolling_7", "occupancy_rate_rolling_14",
    "CAPACITY_ACTUAL_ROOM", "CAPACITY_FUNDED_ROOM", "UNOCCUPIED_ROOMS", "UNAVAILABLE_ROOMS",
    "pressure", "offline_pct", "funding_mismatch",
    "LOCATION_ADDRESS_enc", "LOCATION_POSTAL_CODE_enc", "LOCATION_CITY_enc"
]

def input_fn(request_body, request_content_type):
    if request_content_type == 'application/json':
        input_data = json.loads(request_body)
        df = pd.DataFrame([input_data])
        # Encode locations
        df["LOCATION_ADDRESS_enc"] = le_addr.transform(df["LOCATION_ADDRESS"])
        df["LOCATION_POSTAL_CODE_enc"] = le_postal.transform(df["LOCATION_POSTAL_CODE"])
        df["LOCATION_CITY_enc"] = le_city.transform(df["LOCATION_CITY"])
        return df[features]
    else:
        raise ValueError("Unsupported content type")

def predict_fn(input_data, model):
    predicted_occupancy = float(model.predict(input_data)[0])
    # Compute risk_score
    A = float(input_data["CAPACITY_ACTUAL_ROOM"].iloc[0])
    F = float(input_data["CAPACITY_FUNDED_ROOM"].iloc[0])
    Av = float(input_data["UNOCCUPIED_ROOMS"].iloc[0])
    Un = float(input_data["UNAVAILABLE_ROOMS"].iloc[0])
    eps = 1e-9
    pressure = float(np.clip(1.0 - Av / (A + eps), 0.0, 1.0))
    offline_pct = float(np.clip(Un / (A + eps), 0.0, 1.0))
    raw_mismatch = np.abs(A - F) / (F + eps)
    if not np.isfinite(raw_mismatch):
        raw_mismatch = 0.0
    funding_mismatch = float(np.clip(raw_mismatch, 0.0, 3.0) / 3.0)
    risk_score = float(0.40 * pressure + 0.35 * offline_pct + 0.25 * funding_mismatch)
    return {"predicted_occupancy": predicted_occupancy, "risk_score": risk_score}

def output_fn(prediction, accept):
    if accept == 'application/json':
        return json.dumps(prediction)
    else:
        raise ValueError("Unsupported accept type")