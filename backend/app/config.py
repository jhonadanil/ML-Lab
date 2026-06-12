from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
SCALER_PATH = BASE_DIR / "models" / "scaler.joblib"

SELECTED_FEATURES = [
    "Nº habitaciones",
    "Prop. bajos recursos",
    "Dis. centro empleo",
    "Contaminación",
    "Criminalidad",
]

