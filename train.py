import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import io
import json
from pathlib import Path
from urllib.parse import urlparse
from botocore.exceptions import NoCredentialsError, ClientError
import boto3

DEFAULT_LOCAL_DATA = "Daily shelter overnight occupancy (2).csv"
DEFAULT_SAGEMAKER_DATA = "/opt/ml/input/data/train/Daily shelter overnight occupancy (2).csv"
DATA_PATH = os.getenv("DATA_PATH", DEFAULT_LOCAL_DATA)
MODEL_DIR = os.getenv("MODEL_DIR", "./model")
REGION_OUTPUT_PATH = os.getenv("REGION_OUTPUT_PATH", "./highest_risk_regions.json")

def load_dataframe(path: str) -> pd.DataFrame:
    if path.startswith("s3://"):
        parsed = urlparse(path)
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        try:
            obj = boto3.client("s3").get_object(Bucket=bucket, Key=key)
            return pd.read_csv(io.BytesIO(obj["Body"].read()), parse_dates=["OCCUPANCY_DATE"])
        except (NoCredentialsError, ClientError):
            # Local-first fallback for development without AWS credentials.
            local_fallback = Path(DEFAULT_LOCAL_DATA)
            if local_fallback.exists():
                return pd.read_csv(local_fallback, parse_dates=["OCCUPANCY_DATE"])
            raise
    if Path(path).exists():
        return pd.read_csv(path, parse_dates=["OCCUPANCY_DATE"])
    if Path(DEFAULT_LOCAL_DATA).exists():
        return pd.read_csv(DEFAULT_LOCAL_DATA, parse_dates=["OCCUPANCY_DATE"])
    if Path(DEFAULT_SAGEMAKER_DATA).exists():
        return pd.read_csv(DEFAULT_SAGEMAKER_DATA, parse_dates=["OCCUPANCY_DATE"])
    return pd.read_csv(path, parse_dates=["OCCUPANCY_DATE"])

# Load data
df = load_dataframe(DATA_PATH)
df = df.rename(columns={"OCCUPANCY_DATE": "occupancy_date"})
df = df.set_index("occupancy_date").sort_index()

if len(df) > 0:
    _latest_ts = df.index.max()
    DATA_SNAPSHOT_THROUGH = (
        pd.Timestamp(_latest_ts).strftime("%Y-%m-%d") if pd.notna(_latest_ts) else None
    )
else:
    DATA_SNAPSHOT_THROUGH = None

# Remove rows with no room-capacity data
_room_cap = [
    "CAPACITY_ACTUAL_ROOM",
    "CAPACITY_FUNDING_ROOM",
    "UNOCCUPIED_ROOMS",
    "UNAVAILABLE_ROOMS",
]
df = df.dropna(subset=_room_cap, how="all")

# Time-series panel: one row per location per day
LOC_KEYS_TS = ["LOCATION_ADDRESS", "LOCATION_POSTAL_CODE", "LOCATION_CITY"]

_base = df.reset_index()
_num_for_ts = [
    "OCCUPIED_ROOMS",
    "OCCUPANCY_RATE_ROOMS",
    "SERVICE_USER_COUNT",
    "CAPACITY_ACTUAL_ROOM",
    "CAPACITY_FUNDING_ROOM",
    "UNOCCUPIED_ROOMS",
    "UNAVAILABLE_ROOMS",
]
_num_for_ts = [c for c in _num_for_ts if c in _base.columns]

_agg_ts = {c: "mean" for c in _num_for_ts}
_agg_ts["LOCATION_NAME"] = "first"

ts_daily = (
    _base.groupby(LOC_KEYS_TS + ["occupancy_date"], as_index=False)
    .agg(_agg_ts)
    .sort_values(LOC_KEYS_TS + ["occupancy_date"])
)

def _add_ts_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("occupancy_date").copy()
    d = g["occupancy_date"].dt
    g["year"] = d.year
    g["month"] = d.month
    g["day"] = d.day
    g["day_of_week"] = d.dayofweek

    occ = g["OCCUPIED_ROOMS"]
    g["lag_1"] = occ.shift(1)
    g["lag_7"] = occ.shift(7)
    g["rolling_7"] = occ.rolling(window=7, min_periods=1).mean()
    g["rolling_14"] = occ.rolling(window=14, min_periods=1).mean()

    if "OCCUPANCY_RATE_ROOMS" in g.columns:
        r = g["OCCUPANCY_RATE_ROOMS"]
        g["occupancy_rate_lag_1"] = r.shift(1)
        g["occupancy_rate_lag_7"] = r.shift(7)
        g["occupancy_rate_rolling_7"] = r.rolling(window=7, min_periods=1).mean()
        g["occupancy_rate_rolling_14"] = r.rolling(window=14, min_periods=1).mean()

    return g

_ts_parts = [_add_ts_features(g) for _, g in ts_daily.groupby(LOC_KEYS_TS, sort=False)]
ts_location = pd.concat(_ts_parts, ignore_index=True)
ts_location = ts_location.sort_values(LOC_KEYS_TS + ["occupancy_date"]).reset_index(drop=True)

# Capacity relationships
eps = 1e-9
cap = ts_location.copy()
cap["CAPACITY_FUNDED_ROOM"] = cap["CAPACITY_FUNDING_ROOM"]
cap["CAPACITY_AVAILABLE_ROOM"] = cap["UNOCCUPIED_ROOMS"]
cap["CAPACITY_UNAVAILABLE_ROOM"] = cap["UNAVAILABLE_ROOMS"]

A = cap["CAPACITY_ACTUAL_ROOM"].astype(float)
F = cap["CAPACITY_FUNDED_ROOM"].astype(float)
Av = cap["CAPACITY_AVAILABLE_ROOM"].astype(float)
Un = cap["CAPACITY_UNAVAILABLE_ROOM"].astype(float)

cap["pressure"] = (1.0 - Av / (A + eps)).clip(0.0, 1.0)
cap["offline_pct"] = (Un / (A + eps)).clip(0.0, 1.0)
cap["funding_mismatch"] = (
    (np.abs(A - F) / (F + eps)).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 3.0) / 3.0
)
cap["risk_score"] = 0.40 * cap["pressure"] + 0.35 * cap["offline_pct"] + 0.25 * cap["funding_mismatch"]

# 7-day trailing mean of risk per shelter (smoothed; reduces single-day spikes)
cap = cap.sort_values(LOC_KEYS_TS + ["occupancy_date"])
cap["risk_7d_mean"] = (
    cap.groupby(LOC_KEYS_TS, sort=False)["risk_score"]
    .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
)


def _risk_trend_metrics(g: pd.DataFrame) -> tuple[str, float | None, float | None]:
    """Direction vs prior 6 days (same shelter), plus prior mean and delta from latest raw score."""
    g = g.sort_values("occupancy_date")
    if len(g) < 2:
        return "flat", None, None
    last_rs = float(g["risk_score"].iloc[-1])
    prior = g["risk_score"].iloc[:-1].tail(6)
    if len(prior) == 0:
        return "flat", None, None
    prev_mean = float(prior.mean())
    delta = last_rs - prev_mean
    if last_rs > prev_mean + 0.02:
        direction = "up"
    elif last_rs < prev_mean - 0.02:
        direction = "down"
    else:
        direction = "flat"
    return direction, round(prev_mean, 4), round(delta, 4)


target_regions = ["Toronto", "Mississauga", "Etobicoke", "Scarborough", "North York", "Vaughan"]
region_rows = []
for region in target_regions:
    region_df = cap[cap["LOCATION_CITY"] == region].copy()
    region_df = region_df.dropna(subset=["LOCATION_ADDRESS"])
    if region_df.empty:
        region_rows.append({
            "region": region,
            "status": "No data",
            "risk_score": None,
            "risk_level": "Unknown",
            "location_name": None,
            "address": None,
            "city": region,
            "postal_code": None,
            "occupancy_rate_rooms": None,
            "occupied_rooms": None,
            "occupancy_date": None
        })
        continue

    # One row per shelter at its latest date; rank by smoothed 7-day mean risk
    idx_latest = region_df.groupby(LOC_KEYS_TS, sort=False)["occupancy_date"].idxmax()
    at_latest = region_df.loc[idx_latest].copy()
    top = at_latest.sort_values("risk_7d_mean", ascending=False).iloc[0]
    score = float(top["risk_7d_mean"])
    score_snapshot = float(top["risk_score"])
    if score >= 0.8:
        risk_level = "Critical"
    elif score >= 0.6:
        risk_level = "High"
    elif score >= 0.4:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    loc_mask = (
        (region_df["LOCATION_ADDRESS"] == top["LOCATION_ADDRESS"])
        & (region_df["LOCATION_POSTAL_CODE"] == top["LOCATION_POSTAL_CODE"])
        & (region_df["LOCATION_CITY"] == top["LOCATION_CITY"])
    )
    risk_trend, risk_prior_6d_mean, risk_trend_delta = _risk_trend_metrics(region_df.loc[loc_mask])

    A_row = float(top["CAPACITY_ACTUAL_ROOM"]) if pd.notna(top.get("CAPACITY_ACTUAL_ROOM")) else None
    F_row = float(top["CAPACITY_FUNDED_ROOM"]) if pd.notna(top.get("CAPACITY_FUNDED_ROOM")) else None
    Av_row = float(top["UNOCCUPIED_ROOMS"]) if pd.notna(top.get("UNOCCUPIED_ROOMS")) else None
    Un_row = float(top["UNAVAILABLE_ROOMS"]) if pd.notna(top.get("UNAVAILABLE_ROOMS")) else None
    funding_gap_rooms = None
    if Av_row is not None and F_row is not None:
        funding_gap_rooms = round(Av_row - F_row, 2)
    availability_ratio = None
    if Av_row is not None and A_row is not None and A_row > 0:
        availability_ratio = round(Av_row / A_row, 4)

    region_rows.append({
        "region": region,
        "status": "From data",
        "risk_score": round(score, 4),
        "risk_score_snapshot": round(score_snapshot, 4),
        "risk_trend": risk_trend,
        "risk_prior_6d_mean": risk_prior_6d_mean,
        "risk_trend_delta": risk_trend_delta,
        "risk_level": risk_level,
        "location_name": str(top.get("LOCATION_NAME", "")),
        "address": str(top.get("LOCATION_ADDRESS", "")),
        "city": str(top.get("LOCATION_CITY", region)),
        "postal_code": str(top.get("LOCATION_POSTAL_CODE", "")),
        "occupancy_rate_rooms": float(top["OCCUPANCY_RATE_ROOMS"]) if pd.notna(top.get("OCCUPANCY_RATE_ROOMS")) else None,
        "occupied_rooms": float(top["OCCUPIED_ROOMS"]) if pd.notna(top.get("OCCUPIED_ROOMS")) else None,
        "occupancy_date": top["occupancy_date"].strftime("%Y-%m-%d"),
        "pressure": round(float(top["pressure"]), 4),
        "offline_pct": round(float(top["offline_pct"]), 4),
        "funding_mismatch": round(float(top["funding_mismatch"]), 4),
        "capacity_actual_room": A_row,
        "capacity_funded_room": F_row,
        "unoccupied_rooms": Av_row,
        "unavailable_rooms": Un_row,
        "availability_ratio": availability_ratio,
        "funding_gap_rooms": funding_gap_rooms,
    })

with open(REGION_OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(
        {
            "data_snapshot_through": DATA_SNAPSHOT_THROUGH,
            "regions": region_rows,
        },
        f,
        indent=2,
    )

# Encode locations
le_addr = LabelEncoder()
le_postal = LabelEncoder()
le_city = LabelEncoder()
cap["LOCATION_ADDRESS_enc"] = le_addr.fit_transform(cap["LOCATION_ADDRESS"])
cap["LOCATION_POSTAL_CODE_enc"] = le_postal.fit_transform(cap["LOCATION_POSTAL_CODE"])
cap["LOCATION_CITY_enc"] = le_city.fit_transform(cap["LOCATION_CITY"])

# Features
features = [
    "year", "month", "day", "day_of_week",
    "lag_1", "lag_7", "rolling_7", "rolling_14",
    "occupancy_rate_lag_1", "occupancy_rate_lag_7", "occupancy_rate_rolling_7", "occupancy_rate_rolling_14",
    "CAPACITY_ACTUAL_ROOM", "CAPACITY_FUNDED_ROOM", "UNOCCUPIED_ROOMS", "UNAVAILABLE_ROOMS",
    "pressure", "offline_pct", "funding_mismatch",
    "LOCATION_ADDRESS_enc", "LOCATION_POSTAL_CODE_enc", "LOCATION_CITY_enc"
]

# Drop NaN
cap = cap.dropna(subset=features + ["OCCUPIED_ROOMS"])

X = cap[features]
y = cap["OCCUPIED_ROOMS"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model and encoders
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(model, os.path.join(MODEL_DIR, 'model.joblib'))
joblib.dump(le_addr, os.path.join(MODEL_DIR, 'le_addr.joblib'))
joblib.dump(le_postal, os.path.join(MODEL_DIR, 'le_postal.joblib'))
joblib.dump(le_city, os.path.join(MODEL_DIR, 'le_city.joblib'))