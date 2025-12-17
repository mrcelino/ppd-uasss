from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# =========================================================
# Load models & preprocessors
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
    docs_url="/swagger",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# =========================================================
# Columns (HARUS sama dengan training)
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

# ✅ Hanya fitur yang wajar drift (environment-dependent)
ADAPTIVE_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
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

# mapping kolom CSV kamu -> nama kolom model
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
    global PROD_DF, PROD_MEAN, PROD_STD

    if not os.path.exists(CSV_PATH):
        PROD_DF, PROD_MEAN, PROD_STD = None, None, None
        print(f"[WARN] CSV not found: {CSV_PATH}")
        return

    PROD_DF = pd.read_csv(CSV_PATH)

    # rename kolom agar match ke nama fitur model
    rename_map = {k: v for k, v in CSV_TO_MODEL_COLS.items() if k in PROD_DF.columns}
    PROD_DF = PROD_DF.rename(columns=rename_map)

    existing = [c for c in RAW_NUM_COLS if c in PROD_DF.columns]
    if len(existing) == 0:
        PROD_MEAN, PROD_STD = None, None
        print(f"[WARN] CSV loaded but numeric cols not found. CSV cols: {list(PROD_DF.columns)}")
        return

    PROD_MEAN = PROD_DF[existing].mean(numeric_only=True)
    PROD_STD = PROD_DF[existing].std(numeric_only=True).replace(0, 1.0)

    print(f"[INFO] CSV loaded: {CSV_PATH} | shape={PROD_DF.shape}")
    print(f"[INFO] CSV mean/std computed for cols: {existing}")
    print(f"[INFO] Partial adaptation enabled for: {ADAPTIVE_COLS}")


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
# Build features (partial adaptation + feature engineering)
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

    # ✅ PARTIAL ADAPTATION (hanya suhu)
    # Jangan adaptasi semua fitur karena bisa bikin iso/model jadi "asing"
    if PROD_MEAN is not None and PROD_STD is not None:
        adaptive = [c for c in ADAPTIVE_COLS if c in df.columns and c in PROD_MEAN.index]
        if adaptive:
            df[adaptive] = (df[adaptive] - PROD_MEAN[adaptive]) / PROD_STD[adaptive]

    # Encode Type (harus sama seperti training)
    df["Type"] = type_encoder.transform(df["Type"])

    # Feature engineering (sama seperti training)
    df["Temp_Diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Torque_x_Wear"] = df["Torque [Nm]"] * df["Tool wear [min]"]
    df["Speed_per_Torque"] = df["Rotational speed [rpm]"] / (df["Torque [Nm]"] + 1)

    return df


# =========================================================
# Endpoint predict
# =========================================================
@app.post("/predict")
def predict(data: SensorInput):
    df = build_features(data)
    X = df[FEATURE_COLUMNS]

    # Scaling untuk anomaly + binary (sesuai training)
    X_bin_scaled = scaler_bin.transform(X)
    X_bin_scaled_df = pd.DataFrame(X_bin_scaled, columns=FEATURE_COLUMNS)  # biar LGBM nggak warning

    # IsolationForest (pakai numpy karena fitted tanpa feature names)
    anomaly_flag = iso.predict(X_bin_scaled)[0]
    if anomaly_flag == -1:
        return {"status": "anomaly", "message": "Unknown / Anomaly detected"}

    # Binary (failure or normal)
    is_failure = int(binary_model.predict(X_bin_scaled_df)[0])
    if is_failure == 0:
        return {"status": "normal", "prediction": "Normal"}

    # Multiclass (jenis failure)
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
        "csv_loaded": PROD_DF is not None,
        "partial_adaptation_cols": ADAPTIVE_COLS,
    }
