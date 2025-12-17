from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# =========================================================
# Load models & preprocessors
# =========================================================
# iso = joblib.load("model_iso.pkl")  # Not used anymore, replaced with quantile-based bounds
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
    docs_url="/swagger",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# =========================================================
# Columns (HARUS sama seperti training)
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
# CSV produksi (referensi distribusi) + mean/std
# =========================================================
CSV_PATH = os.getenv("CSV_PATH", "sensor_readings_rows.csv")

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
PROD_QUANTILE_LOWER = None  # Min bounds (renamed for backward compatibility)
PROD_QUANTILE_UPPER = None  # Max bounds (renamed for backward compatibility)


@app.on_event("startup")
def load_csv_on_startup():
    global PROD_DF, PROD_MEAN, PROD_STD, PROD_QUANTILE_LOWER, PROD_QUANTILE_UPPER

    if not os.path.exists(CSV_PATH):
        PROD_DF, PROD_MEAN, PROD_STD = None, None, None
        PROD_QUANTILE_LOWER, PROD_QUANTILE_UPPER = None, None
        print(f"[WARN] CSV not found: {CSV_PATH}")
        return

    PROD_DF = pd.read_csv(CSV_PATH)

    # rename kolom supaya match ke model
    rename_map = {k: v for k, v in CSV_TO_MODEL_COLS.items() if k in PROD_DF.columns}
    PROD_DF = PROD_DF.rename(columns=rename_map)

    existing = [c for c in RAW_NUM_COLS if c in PROD_DF.columns]
    if len(existing) == 0:
        PROD_MEAN, PROD_STD = None, None
        PROD_QUANTILE_LOWER, PROD_QUANTILE_UPPER = None, None
        print(f"[WARN] CSV loaded but numeric cols not found. CSV cols: {list(PROD_DF.columns)}")
        return

    PROD_MEAN = PROD_DF[existing].mean(numeric_only=True)
    PROD_STD = PROD_DF[existing].std(numeric_only=True).replace(0, 1.0)
    
    # Use MIN/MAX bounds instead of quantiles (all CSV data is in-distribution)
    PROD_QUANTILE_LOWER = PROD_DF[existing].min()
    PROD_QUANTILE_UPPER = PROD_DF[existing].max()

    print(f"[INFO] CSV loaded: {CSV_PATH} | shape={PROD_DF.shape}")
    print(f"[INFO] CSV mean/std computed for cols: {existing}")
    print(f"[INFO] Min/Max bounds computed for anomaly detection (all CSV data in-distribution)")


# =========================================================
# Input schema
# =========================================================
class SensorInput(BaseModel):
    type: str
    air_temperature: float
    process_temperature: float
    rotational_speed: float
    torque: float
    tool_wear: float


# =========================================================
# Build features (TIDAK adaptasi input untuk model)
# =========================================================
def build_features_for_model(data: SensorInput) -> pd.DataFrame:
    df = pd.DataFrame([{
        "Type": data.type,
        "Air temperature [K]": data.air_temperature,
        "Process temperature [K]": data.process_temperature,
        "Rotational speed [rpm]": data.rotational_speed,
        "Torque [Nm]": data.torque,
        "Tool wear [min]": data.tool_wear,
    }])

    # Encode Type (sama seperti training)
    df["Type"] = type_encoder.transform(df["Type"])

    # Feature engineering (sama seperti training)
    df["Temp_Diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Torque_x_Wear"] = df["Torque [Nm]"] * df["Tool wear [min]"]
    df["Speed_per_Torque"] = df["Rotational speed [rpm]"] / (df["Torque [Nm]"] + 1)

    return df


# =========================================================
# Helper: Check if data is out of distribution
# =========================================================
def is_out_of_distribution(data: SensorInput) -> bool:
    """
    Check if input data is outside the min/max range from CSV.
    Returns True if ANY feature is out of bounds (anomaly).
    """
    if PROD_QUANTILE_LOWER is None or PROD_QUANTILE_UPPER is None:
        return False  # No bounds available, skip check
    
    checks = {
        "Air temperature [K]": data.air_temperature,
        "Process temperature [K]": data.process_temperature,
        "Rotational speed [rpm]": data.rotational_speed,
        "Torque [Nm]": data.torque,
        "Tool wear [min]": data.tool_wear,
    }
    
    for col, value in checks.items():
        if col not in PROD_QUANTILE_LOWER or col not in PROD_QUANTILE_UPPER:
            continue
        
        lower = float(PROD_QUANTILE_LOWER[col])
        upper = float(PROD_QUANTILE_UPPER[col])
        
        if value < lower or value > upper:
            return True  # Out of distribution
    
    return False  # All features within bounds


# =========================================================
# Helper: distribution info (z-score) dari CSV produksi
# (buat pembelajaran, TIDAK masuk ke model)
# =========================================================
def get_distribution_info(data: SensorInput):
    if PROD_MEAN is None or PROD_STD is None:
        return None

    # hitung z-score untuk suhu saja (contoh paling relevan)
    # kalau std 0 sudah diganti 1.0 di startup
    air_z = (data.air_temperature - float(PROD_MEAN["Air temperature [K]"])) / float(PROD_STD["Air temperature [K]"])
    proc_z = (data.process_temperature - float(PROD_MEAN["Process temperature [K]"])) / float(PROD_STD["Process temperature [K]"])
    tempdiff = data.process_temperature - data.air_temperature

    return {
        "reference": "production_csv",
        "air_temperature_z": float(air_z),
        "process_temperature_z": float(proc_z),
        "temp_diff": float(tempdiff),
        "note": "z-score hanya untuk referensi pembelajaran (input ke model tidak diubah)"
    }


# =========================================================
# Endpoint predict
# =========================================================
@app.post("/predict")
def predict(data: SensorInput):
    # Check distribution bounds FIRST (before model)
    if is_out_of_distribution(data):
        return {
            "status": "anomaly",
            "message": "Data outside production distribution (min-max range from CSV)"
        }
    
    # Build features for model (tanpa adaptasi)
    df = build_features_for_model(data)
    X = df[FEATURE_COLUMNS]

    # Scaling untuk binary classification (sesuai training)
    X_bin_scaled = scaler_bin.transform(X)
    X_bin_scaled_df = pd.DataFrame(X_bin_scaled, columns=FEATURE_COLUMNS)

    # Binary classification (failure vs normal)
    is_failure = int(binary_model.predict(X_bin_scaled_df)[0])
    if is_failure == 0:
        return {
            "status": "normal",
            "prediction": "Normal"
        }

    # Multiclass classification (failure type)
    X_multi_scaled = scaler_m.transform(X)
    X_multi_scaled_df = pd.DataFrame(X_multi_scaled, columns=FEATURE_COLUMNS)
    failure_class = int(multi_model.predict(X_multi_scaled_df)[0])

    return {
        "status": "failure",
        "failure_type": LABEL_MAP.get(failure_class, "Unknown"),
        "failure_code": failure_class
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


@app.get("/debug/bounds")
def debug_bounds():
    """Debug endpoint to check quantile bounds"""
    if PROD_QUANTILE_LOWER is None or PROD_QUANTILE_UPPER is None:
        return {"error": "Quantile bounds not loaded"}
    
    return {
        "lower_bounds": PROD_QUANTILE_LOWER.to_dict(),
        "upper_bounds": PROD_QUANTILE_UPPER.to_dict()
    }
