from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import os

# =========================================================
# Load models & preprocessors (sekali saat app start)
# =========================================================
iso = joblib.load("model_iso.pkl")
binary_model = joblib.load("model_binary_best.pkl")
multi_model = joblib.load("model_multi_best.pkl")
type_encoder = joblib.load("type_encoder.pkl")
scaler_bin = joblib.load("scaler_bin.pkl")
scaler_m = joblib.load("scaler_m.pkl")

# =========================================================
# FastAPI app
# =========================================================
app = FastAPI(
    title="Predictive Maintenance API",
    description="Anomaly Detection + Failure Classification API",
    version="1.0.0",
    docs_url="/swagger",          # lebih aman di HF daripada /docs
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# =========================================================
# Feature columns (HARUS sama dengan training)
# =========================================================
FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temp_Diff",
    "Torque_x_Wear",
    "Speed_per_Torque",
]

RAW_NUM_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

LABEL_MAP = {
    0: "Normal",
    1: "Tool Wear Failure (TWF)",
    2: "Heat Dissipation Failure (HDF)",
    3: "Power Failure (PWF)",
    4: "Overstrain Failure (OSF)",
    5: "Random Failure (RNF)",
}

# =========================================================
# Load CSV produksi (REFERENSI distribusi) + mean/std
# =========================================================
CSV_PATH = os.getenv("CSV_PATH", "sensor_readings_rows.csv")

# mapping kolom CSV kamu -> kolom yang dipakai model
CSV_TO_MODEL_COLS = {
    "air_temp": "Air temperature [K]",
    "process_temp": "Process temperature [K]",
    "rotational_speed": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "tool_wear": "Tool wear [min]",
}

PROD_DF = None
PROD_MEAN = None
PROD_STD = None


@app.on_event("startup")
def load_csv_on_startup():
    """
    Load CSV sekali saat startup untuk hitung mean/std (referensi distribusi).
    Tidak melatih ulang model.
    """
    global PROD_DF, PROD_MEAN, PROD_STD

    if not os.path.exists(CSV_PATH):
        PROD_DF, PROD_MEAN, PROD_STD = None, None, None
        print(f"[WARN] CSV not found: {CSV_PATH}")
        return

    PROD_DF = pd.read_csv(CSV_PATH)

    # rename kolom agar match dengan nama fitur model
    rename_map = {k: v for k, v in CSV_TO_MODEL_COLS.items() if k in PROD_DF.columns}
    PROD_DF = PROD_DF.rename(columns=rename_map)

    # cek kolom yang tersedia
    existing = [c for c in RAW_NUM_COLS if c in PROD_DF.columns]
    if len(existing) == 0:
        PROD_MEAN, PROD_STD = None, None
        print(f"[WARN] CSV loaded but numeric cols not found. CSV cols: {list(PROD_DF.columns)}")
        return

    # hitung mean/std
    PROD_MEAN = PROD_DF[existing].mean(numeric_only=True)
    PROD_STD = PROD_DF[existing].std(numeric_only=True).replace(0, 1.0)

    print(f"[INFO] CSV loaded: {CSV_PATH} | shape={PROD_DF.shape}")
    print(f"[INFO] CSV mean/std computed for cols: {existing}")


# =========================================================
# Input schema (JSON)
# =========================================================
class SensorInput(BaseModel):
    type: str                     # "L", "M", "H"
    air_temperature: float
    process_temperature: float
    rotational_speed: float
    torque: float
    tool_wear: float


# =========================================================
# Build features + (optional) normalize by CSV mean/std
# =========================================================
def build_features(data: SensorInput) -> pd.DataFrame:
    df = pd.DataFrame([{
        "Type": data.type,
        "Air temperature [K]": data.air_temperature,
        "Process temperature [K]": data.process_temperature,
        "Rotational speed [rpm]": data.rotational_speed,
        "Torque [Nm]": data.torque,
        "Tool wear [min]": data.tool_wear,
    }])

    # 1) Normalisasi berdasarkan distribusi CSV (sesuai permintaan dosen)
    #    Jika CSV tidak tersedia -> skip (tetap bisa predict)
    if PROD_MEAN is not None and PROD_STD is not None:
        cols = [c for c in RAW_NUM_COLS if c in PROD_MEAN.index]
        df[cols] = (df[cols] - PROD_MEAN[cols]) / PROD_STD[cols]

    # 2) Encode Type (sama seperti training)
    df["Type"] = type_encoder.transform(df["Type"])

    # 3) Feature engineering (HARUS sama dengan training)
    df["Temp_Diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Torque_x_Wear"] = df["Torque [Nm]"] * df["Tool wear [min]"]
    df["Speed_per_Torque"] = df["Rotational speed [rpm]"] / (df["Torque [Nm]"] + 1)

    return df


# =========================================================
# Prediction endpoint
# =========================================================
@app.post("/predict")
def predict(data: SensorInput):
    # 1) Build features
    df = build_features(data)
    X = df[FEATURE_COLUMNS]

    # 2) Scaling untuk anomaly + binary
    X_bin_scaled = scaler_bin.transform(X)

    # buat DataFrame agar LGBM tidak warning "feature names"
    X_bin_scaled_df = pd.DataFrame(X_bin_scaled, columns=FEATURE_COLUMNS)

    # 3) Anomaly detection (hindari warning: iso fitted without feature names)
    anomaly_flag = iso.predict(X_bin_scaled)[0]  # PAKAI numpy array
    if anomaly_flag == -1:
        return {
            "status": "anomaly",
            "message": "Unknown / Anomaly detected",
        }

    # 4) Binary classification (LGBM)
    is_failure = int(binary_model.predict(X_bin_scaled_df)[0])
    if is_failure == 0:
        return {
            "status": "normal",
            "prediction": "Normal",
        }

    # 5) Multiclass classification (LGBM)
    X_multi_scaled = scaler_m.transform(X)
    X_multi_scaled_df = pd.DataFrame(X_multi_scaled, columns=FEATURE_COLUMNS)
    failure_class = int(multi_model.predict(X_multi_scaled_df)[0])

    return {
        "status": "failure",
        "failure_type": LABEL_MAP.get(failure_class, "Unknown"),
        "failure_code": failure_class,
    }


# =========================================================
# Health check
# =========================================================
@app.get("/")
def health_check():
    return {
        "status": "API is running",
        "csv_loaded": PROD_DF is not None
    }
